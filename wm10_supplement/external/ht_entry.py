"""Register the project policy only for this process. Single-worker evaluation preserves the registration."""
import os,sys
if __name__=='__main__':
    if os.getenv('WM10_HT')!='single' or not __debug__:raise SystemExit('Use external/official.py')
    import humantracker.eval.backends as backends
    if sys.argv[sys.argv.index('--tracker')+1]=='wm10':
        backends.BACKEND_MODULES['wm10']='wm10_backend'
        backends.BACKEND_NAMES=tuple(backends.BACKEND_MODULES)
    from humantracker.eval.eval_parallel_tracker import main
    main()
