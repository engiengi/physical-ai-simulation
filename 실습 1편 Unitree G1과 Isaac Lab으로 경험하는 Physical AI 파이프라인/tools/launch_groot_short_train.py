"""Run the pinned GR00T fine-tuner with unused-parameter detection.

The single-GPU short path can leave some visual parameters without gradients.
The upstream default disables DDP unused-parameter detection, which fails at
iteration two. Keep its model, data, optimizer and loss unchanged; only enable
DDP detection in this process. Upstream source files are not modified.
"""
import runpy


def main():
    from gr00t.experiment import experiment

    original = experiment.TrainingArguments

    def training_arguments(*args, **kwargs):
        kwargs["ddp_find_unused_parameters"] = True
        return original(*args, **kwargs)

    experiment.TrainingArguments = training_arguments
    try:
        runpy.run_module("gr00t.experiment.launch_finetune", run_name="__main__")
    finally:
        experiment.TrainingArguments = original


if __name__ == "__main__":
    main()
