## STIX Flare Detection
This Jupyter notebook tries to find radio bursts in e-Callisto [1] data based on the flare list from the STIX instrument [2].
There is no causal link between an x-ray flare and a radio burst detected by the e-Callisto network. The two observation have
different physical origins. But I found it interseting to see if there is some connection in the data.

The workflow is:

1. Get the flarelist for a specific data and time range.
2. Filter the list for those only visible form Earth.
3. It then looks up the e-Callisto instruments that were observing around a flare's peek time.
4. We then get the sprectrograms from the instruments on this list and use the _flaresense model_ [3] to check for a burst.
5. If a burst is detected, the spectrogram is written to disk.


**Links**

[1] e-Callisto network: [https://ecallisto.org](https://e-callisto.org)

[2] The Spectrometer Telescope for Imaging X-rays (STIX) on Solar Orbiter [https://datacenter.stix.i4ds.net/](https://datacenter.stix.i4ds.net/)

[3] The flaresense_v2 ML model: [https://huggingface.com/i4ds/flaresense-v2](https://huggingface.com/i4ds/flaresense-v2)

### Third-part Code
This code uses the project _stix_flarelist_science_ by hayesla. I provide a version that can be installed with pip from github.
How to use it
1. Make sure you have an active venv
2. `pip install stix-flarelist-science@git+https://github.com/anawas/stix_flarelist_science.git`

Furthermore, plotly relies in kaleido for plotting static images. Unfortunately, this requires Chrome to be installed. This is very unfortunate. You are required to install Chrome by `ploty_get_chrome`.
