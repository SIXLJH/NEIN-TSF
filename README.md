# NEIN-TSF: Not Every Irregularity is Noise in Time-Series Forecasting

> [!IMPORTANT]
> 🎉 **Happy New Year 2027!** Wishing everyone a wonderful year filled with happiness, success, and exciting research breakthroughs!
>
> 🚀 **Code Release:** The complete implementation of NEIN-TSF will be publicly released before February 6, 2027 (Chinese New Year). Stay tuned!

**ICLR 2027** · Hua Wang, Jinghao Lu, Fan Zhang

[![NEIN-TSF](figures/NEIN-TSF.png)](figures/NEIN-TSF.png)

## Installation

```bash
git clone https://github.com/SIXLJH/NEIN-TSF.git
cd NEIN-TSF
conda create -n nein-tsf python=3.10 -y
conda activate nein-tsf
python -m pip install -r requirements.txt
```

## ETTh1 · 720 → 96

Save [ETTh1.csv](https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv) in `dataset/`.

**Linux**

```bash
bash scripts/linux/run_etth1.sh
```

**Windows**

```bat
.\scripts\windows\run_etth1.bat
```

Results: `runs/<run_id>/metrics.csv` and `runs/<run_id>/experiments.txt`.
