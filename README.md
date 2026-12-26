# WM10 Colab experiment code

This repository contains the supplemental experiment scripts and a Colab L4 setup notebook.

- Start with [Colab setup](colab_setup.ipynb).
- Read the [experiment package guide](wm10_supplement/README.md).
- Check the [task checklist](wm10_supplement/TASKS.md).
- For the early three-seed main experiments and the six comparison baselines, see the [paper experiment source and run guide](paper_experiments/README.md).

The repository does not contain the manuscript source, model weights, or motion datasets. Put the paper runtime ZIP and licensed assets in your own Google Drive, then follow the Colab notebook. Use only the one explicitly selected task first.

The wm10_supplement runner defaults to physical GPU 1 for the original shared server. Colab has one visible GPU, so the notebook explicitly selects physical GPU 0. The runner does not access GPU 0 on the shared server unless that setting is changed.

## License

The original software contributions for this project are available under the [MIT License](LICENSE). Bundled upstream code retains its own copyright and license terms:

- BlinkMimic-derived code: [MIT license](paper_experiments/LICENSE) and [third-party notices](paper_experiments/THIRD_PARTY_NOTICES.md).
- InstantTrack: [v1.2 license](paper_experiments/baselines/upstream/it12/LICENSE) and [v1.4 license](paper_experiments/baselines/upstream/it14/LICENSE), with notices alongside each snapshot.
- XMimic: [MIT license](paper_experiments/baselines/upstream/xm/LICENSE) with notices alongside the snapshot.
- HumanTracker evaluation geometry: [Apache License 2.0](paper_experiments/evaluation/humantracker_upstream/LICENSE). NDM Gym is an external dependency and is not redistributed here.

The project license does not grant rights to the manuscript, motion datasets, robot assets, or model weights. Obtain external inputs under their own terms.

## Local updates

Edit the files in wm10_supplement/, review git diff, then run git add, git commit, and git push. In Colab, pull the latest commit before starting a new run. Keep private credentials, model weights, motion files, logs, and run outputs out of Git.
