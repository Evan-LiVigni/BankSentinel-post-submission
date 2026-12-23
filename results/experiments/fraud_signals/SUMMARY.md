# Fraud and hidden-loss signals from the research

Code: `src/fraud_signals.py`. New data: income earned but not collected (FDIC field OAIENC) for every bank and quarter (`data/raw/fdic_oaienc_20261215.csv.gz`).

## What researchers have tried

* **FDIC study of 1989-2015 failures** (O'Keefe and Yom, FDIC CFR working paper 2017-06): about 37% of failed banks had insider abuse or fraud. Two years before failing, fraud banks reported a *better* condition than other failing banks: lower nonperforming loans, faster growth, and (2007-2015) more interest earned but not collected. Their reading: fraud banks overstate income and under-report losses. Their Benford tests and neural network did not work well enough to use.
* **Bank accounting research** (Beatty and Liao 2014 and many since): model a bank's loan-loss provision from its visible credit risk; what is left over is "discretionary". Under-provisioning hides losses and props up income and capital.

## Signals tested (each with its reason)

| Signal | What it measures | Why it should point to fraud or hidden losses |
|---|---|---|
| Uncollected interest vs peers | Interest booked but not received / assets, vs the median bank that quarter | Interest on loans that aren't really paying, or are fake, is booked as income but never arrives, so it piles up |
| Uncollected interest vs similar banks | The same, compared only with banks of similar loan mix, size and margin | Farm loans often pay interest once a year, so farm lenders legitimately carry more |
| Abnormal provision | Provision minus what banks with the same bad-loan trend, growth, size and loan mix set aside that quarter | Under-provisioning makes income and capital look better than they are |
| Bad loans vs expected ("too clean") | Noncurrent loans minus what similar banks report that quarter | A bank hiding problem loans reports fewer than its peers (what FDIC found at fraud banks) |

All four come from one quarter's reports, compared only with other banks in the same quarter, so nothing from the future is used.

## Results

**In the model (validation 2011-2014, PR-AUC vs version 2 = 0.468):** no signal helped.

| Added to version 2 | Validation PR-AUC | vs v2 (95% CI) |
|---|---|---|
| Uncollected interest vs peers | 0.457 | -0.011 (-0.041 to +0.021) |
| Uncollected interest vs similar banks | 0.461 | -0.008 (-0.040 to +0.025) |
| Abnormal provision | 0.463 | -0.006 (-0.036 to +0.027) |
| Bad loans vs expected | 0.468 | -0.000 (-0.033 to +0.031) |
| Three together | 0.442 | -0.026 (-0.062 to +0.007) |

**Known fraud failures** (share of banks that looked *more* suspicious that quarter; lower = more unusual):

| Bank | Uncollected interest vs similar banks | Abnormal provision | Bad loans vs expected |
|---|---|---|---|
| Orion Bank (2009), last report | 43% | **0.7%** | 70% |
| FirstCity Bank (2009), last report | 27% | **2.3%** | 98% |
| Washington Federal (2017), 2 years before | 46% | 45% | **1.7%** |
| Enloe State Bank (2019), last report | **2.3%** | 5.3% | 6.5% |
| First NB of Lindsay (2024), 2 years before | **0.2%** | 85% | 93% |

Each fraud bank lights up on at least one signal, and Lindsay's uncollected interest was among the most unusual in the country for two years. But a different signal fires for each bank, the 2017-2024 banks are test-period banks (shown only, nothing tuned on them), and the 2009 banks only showed under-provisioning, which many distressed banks do.

**As stand-alone red flags** (the most unusual 1% of banks each quarter): in validation the model missed 55 failing bank-quarters. The abnormal-provision flag would have caught 9 of them but added about 875 extra flagged bank-quarters (about 55 extra banks to watch each quarter); the others caught 2-6. That is too many false alarms to be worth it.

## Conclusion

Keep these out of the model. The research signals are logical and do flag the fraud banks we know about, but on the data we use for decisions they add nothing beyond version 2 and raise far more false alarms than they catch. Insider fraud is mostly found by examiners looking at loan files, which public quarterly totals cannot replace. If the team wants, the app could show "uncollected interest unusually high vs similar banks" as context on a bank's page, labelled as unusual rather than as fraud; it would not change the score.
