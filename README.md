# Interpretability of MindEye2

This repo contains the output of Adam S. Lowet's work trial with Goodfire, Nov. 10-14, 2025. I first cloned [MindEyeV2](https://github.com/MedARC-AI/MindEyeV2) and then added several additional scripts, borrowing from the [goodfire-core](https://github.com/goodfire-ai/goodfire-core) library and examples. See the MindEye2 repo for instructions on how to download additional files from [huggingface](https://huggingface.co/datasets/pscotti/mindeyev2). The `uv` environment is available by running `source src/fmri/.venv/bin/activate`. All code can be found in the `src/` folder. To reproduce the [presented results](src/MindEye2Pub.pdf) end-to-end, do the following:

0. Update `config.yaml`
1. Harvest `prior_out` activations by running `harvest_prior_activations.py`
    - This can also be run in distributed fashion using `python runner.py harvest --partitions $N_PROC`
2. Unify activation metadata by running `python finalize_partitions.py`
3. Train SAEs by running either a complete hyperparameter sweep (`./hyperparameter_sweep.sh`, with parameter values specified in the file) or a single run (with parameters configured in `config.yaml`.) Each batch fits comfortably on a single GPU, so no DDP is used.
4. Once training is complete, identify max activating examples by running `python submit_exemplars_job.py` (depends on `example_pipeline_config.yaml`, in which you can also set `num_workers` >= 1).
5. View dataset examples, max activating examples, feature visualizations, feature attributions, and more within `evaluate_sae.ipynb`.

### Disclaimer (from MindEye2)

Using these files requires that you have already agreed to the Natural Scenes Dataset's Terms and Conditions: https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions

Webdatasets only contain behavioral information, .tar filename numbering correspondings to the scanning session of the subject.

(Always use "new_test" instead of "test" in the wds folders, "test" refers to using the old NSD data from before they released the full set of scanning sessions.) 

behavior numpy files correspond to the following order, in relation to the variables listed here: https://cvnlab.slite.page/p/fRv4lz5V2F/Untitled

"-1" values were used in place of NaN.

behavior = {
- "cocoidx": int(behav.iloc[jj]['73KID'])-1, #0
- "subject": subject,                        #1
- "session": int(behav.iloc[jj]['SESSION']), #2
- "run": int(behav.iloc[jj]['RUN']),         #3
- "trial": int(behav.iloc[jj]['TRIAL']),     #4
- "global_trial": int(i * (tar + 1)),        #5
- "time": int(behav.iloc[jj]['TIME']),       #6
- "isold": int(behav.iloc[jj]['ISOLD']),     #7
- "iscorrect": iscorrect,                    #8
- "rt": rt, # 0 = no RT                      #9
- "changemind": changemind,                  #10
- "isoldcurrent": isoldcurrent,              #11
- "iscorrectcurrent": iscorrectcurrent,      #12
- "total1": total1,                          #13
- "total2": total2,                          #14
- "button": button,                          #15
- "shared1000": is_shared1000,               #16
}