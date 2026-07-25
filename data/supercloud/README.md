# MIT Supercloud Dataset — sample traces

The four CSV files in this directory are **real GPU telemetry from a production
cluster**, redistributed here unmodified so the provenance claims in the project
README can be checked without downloading anything.

| | |
|---|---|
| **Dataset** | The MIT Supercloud Dataset — `datacenter-challenge/202201/gpu/` |
| **Source** | `s3://mit-supercloud-dataset/datacenter-challenge/202201/gpu/` |
| **Licence** | [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) |
| **Hardware** | NVIDIA V100 nodes |
| **This sample** | 4 job traces · 74,201 readings · ~3.7 MB |
| **Full dataset** | ~2 TB |

**Citation**

> Samsi, S., Weiss, M., Bestor, D., et al. "The MIT Supercloud Dataset."
> *2021 IEEE High Performance Extreme Computing Conference (HPEC).* IEEE, 2021.

The licence permits verbatim redistribution for non-commercial purposes with
attribution. These files are unmodified copies, and this project is a
non-commercial university hackathon entry.

## What this data does and does not give us

**Does:** the healthy operating point the simulator starts from — idle and
loaded distributions for temperature, power, utilisation and memory. Those
percentiles are what `autopilot/telemetry/synthetic.py` uses as its baseline
instead of numbers we invented.

**Does not:** failure labels. Supercloud is healthy-operation telemetry. The
degradation curves the simulator applies on top of this baseline come from
documented failure physics, and the mix of fault types follows a published
1,250-GPU field study. That three-way split is stated plainly in the project
README rather than blurred into "we trained on a real dataset".

## Reproducing the derived baselines

```bash
python -m autopilot.data.supercloud
```

Reads every CSV here, splits each reading into idle / loaded at 50 % GPU
utilisation, and writes the summary to `data/supercloud_profile.json`. That
file is committed too, so you can diff your output against it.
