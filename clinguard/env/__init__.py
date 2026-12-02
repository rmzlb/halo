"""ClinGuard-RL Halo environment package.

Halo-free modules (stdlib + clinguard only, importable anywhere): ``reward`` (the per-episode reward), ``driver``
(the step logic shared with ``clinguard.eval.episode``, parity-tested),
``export_grpo`` (Halo prompt rows from the scenario splits) and ``export_sft`` (Halo SFT rows from eval transcripts).
``clinguard_env`` imports Halo and registers the ``clinguard`` environment type; ``train_clinguard`` and
``eval_clinguard`` are the launch wrappers that import it before Halo's stock scripts run.
"""
