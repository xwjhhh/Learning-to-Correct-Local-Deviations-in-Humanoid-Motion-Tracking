import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPECS = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description='Run or preview one baseline job.')
    parser.add_argument('method', choices=SPECS)
    parser.add_argument('seed', type=int, choices=(1, 2, 3))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ndm-root', type=Path)
    parser.add_argument('--xm-python', default=sys.executable)
    parser.add_argument('--xm-assets', type=Path)
    parser.add_argument('--xm-warp-path', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    method, seed = args.method, args.seed
    output = (args.output or ROOT / 'runs' / f'{method}_s{seed}').resolve()
    run = output / f'B00_s{seed}' if method == 'local_empty' else output
    train = run / 'train'
    data = Path(os.environ.get('WM10_DATA', ROOT / 'data')).expanduser().resolve()
    motions = data / 'lafan1_g1'
    flags = [value.format(seed=seed, motions=motions, train=train) for value in SPECS[method]['flags']]
    upstream = HERE / 'upstream' / method
    ndm = (args.ndm_root or HERE / 'ndm-gym').resolve()
    ndm_method = method in ('supermimic', 'supertrack')
    checkpoint = train / 'ckpt_003500.pt'
    if method == 'xm':
        training = [args.xm_python, '-Bu', 'train.py', *flags]
    elif ndm_method:
        training = [sys.executable, '-Bu', str(HERE / 'ndm_backend.py'), *flags]
    else:
        module = 'blinkmimic.train' if method == 'local_empty' else 'instanttrack.train'
        training = [sys.executable, '-Bu', '-m', module, *flags]
    conversion = None
    if method == 'xm':
        converted = output / 'converted'
        conversion = [sys.executable, '-Bu', str(upstream / 'tools/xmimic_to_blink.py'), str(train), str(converted)]
        checkpoint = converted / checkpoint.name
    if method == 'local_empty':
        scoring = [sys.executable, '-Bu', str(HERE / 'evaluation/local_endpoint.py'), str(run), 'endpoint', '1']
    else:
        endpoint = 'world_endpoint.py' if method.startswith('it') else 'fast_endpoint.py'
        scoring = [sys.executable, '-Bu', str(HERE / endpoint), method, str(seed), str(checkpoint), str(output)]
    for command in (training, conversion, scoring):
        if command:
            print(shlex.join(command), flush=True)
    if not args.execute:
        return
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if os.name != 'posix' or not __debug__ or not gpu or ',' in gpu or gpu == '-1':
        parser.error('Execution requires Linux, Python without -O, and a single CUDA_VISIBLE_DEVICES value.')
    if not motions.is_dir() or not (data / 'g1_description/g1_29dof.xml').is_file():
        parser.error('Set WM10_DATA to a prepared LAFAN1/G1 data directory.')
    if ndm_method and not (ndm / 'ndm_gym/train.py').is_file():
        parser.error('Supply --ndm-root for the pinned NDM Gym checkout.')
    if method == 'xm' and (not args.xm_assets or not (args.xm_assets / 'scene.xml').is_file()):
        parser.error('Supply --xm-assets for the prepared XMimic G1 asset directory.')
    with tempfile.TemporaryDirectory(prefix='wm10_baseline_') as temporary:
        work = Path(temporary)
        paper = work / 'paper'
        paper.mkdir()
        (paper / 'src').symlink_to(ROOT / 'runtimes/B00/src', target_is_directory=True)
        (paper / 'data').symlink_to(data, target_is_directory=True)
        geometry = ROOT / 'evaluation/humantracker_upstream'
        scoring_paths = [HERE / 'evaluation', paper / 'src', geometry]
        evaluation = dict(os.environ, WM10_DATA=str(data), HUMANTRACKER_UPSTREAM=str(geometry),
                          CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                          OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', WANDB_MODE='disabled',
                          WM10_LOCAL_SEED=str(seed), NEWTON_CACHE_PATH=str(work / 'newton_cache'))
        working = paper
        if method.startswith('it'):
            working = work / method
            working.mkdir()
            (working / 'src').symlink_to(upstream / 'src', target_is_directory=True)
            (working / 'data').symlink_to(data, target_is_directory=True)
            scoring_paths.append(working / 'src')
            training_paths = [working / 'src']
        elif ndm_method:
            scoring_paths.append(ndm)
            training_paths = scoring_paths
        elif method == 'xm':
            import shutil
            working = work / 'xm'
            shutil.copytree(upstream, working)
            (working / 'assets').mkdir()
            (working / 'assets/g1').symlink_to(args.xm_assets.resolve(), target_is_directory=True)
            (working / 'data').symlink_to(data, target_is_directory=True)
            training_paths = ([args.xm_warp_path.resolve()] if args.xm_warp_path else []) + [working]
        else:
            training_paths = scoring_paths
        evaluation['PYTHONPATH'] = os.pathsep.join(map(str, scoring_paths))
        train_env = dict(evaluation, PYTHONPATH=os.pathsep.join(map(str, training_paths)))
        for key in ('BM_NO_CHECKPOINT', 'BM_EVAL_FD', 'BM_EVAL_EVERY'):
            train_env.pop(key, None)
        if method == 'xm':
            train_env['JAX_PLATFORMS'] = 'cuda,cpu'
        output.mkdir(parents=True, exist_ok=False)
        subprocess.run(training, cwd=working, env=train_env, check=True)
        if conversion:
            subprocess.run(conversion, cwd=paper, env=evaluation, check=True)
        if method == 'local_empty':
            script = HERE / 'evaluation/local_endpoint.py'
            assert script.is_file()
        subprocess.run(scoring, cwd=paper, env=evaluation, check=True)


if __name__ == '__main__':
    main()
