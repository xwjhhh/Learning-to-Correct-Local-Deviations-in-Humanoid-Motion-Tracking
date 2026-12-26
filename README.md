# WM10 Colab experiment code

This repository contains the supplemental experiment scripts and a Colab L4 setup notebook.

- Start with [Colab setup](colab_setup.ipynb).
- Read the [experiment package guide](wm10_supplement/README.md).
- Check the [task checklist](wm10_supplement/TASKS.md).
- For the early three-seed main experiments and the six comparison baselines, see the [paper experiment source and run guide](paper_experiments/README.md).

The repository does not contain the manuscript source, model weights, or motion datasets. Put the paper runtime ZIP and licensed assets in your own Google Drive, then follow the Colab notebook. Use only the one explicitly selected task first.

The wm10_supplement runner defaults to physical GPU 1 for the original shared server. Colab has one visible GPU, so the notebook explicitly selects physical GPU 0. The runner does not access GPU 0 on the shared server unless that setting is changed.

## Local updates

Edit the files in wm10_supplement/, review git diff, then run git add, git commit, and git push. In Colab, pull the latest commit before starting a new run. Keep private credentials, model weights, motion files, logs, and run outputs out of Git.
