## Notes on professor's starter stuff

### code

Prof has given stater code `starter.py` esssentially calculates the following:

    1. exact score of 2D 3-GMM
    2. Euler solver for probability flow ode
    3. labelling a point as "rare": how close is it to component 2 of 3 mixture
    4. 95% wilson confidence interval
    5. runs a loop over dataset to compare solver steps and schedule 

outputs `results.json`. `starter.py` comes in handy as we can use `sample`, `rare_region`, `wilson` functions from it in other scripts.

The following is an example output from stater.py:
```
{
  "case": "development_r0.02_s0.8_seed940",
  "definition": "Probability of nearest-mean region 2, not latent mixture membership",
  "reference_rare_region_probability": 0.06626,
  "reference_wilson_95": [`
    0.06411288423440023,
    0.06847376086848322
  ],
  "latent_rare_weight": 0.02,
  "runs": [
    {
      "score_evaluations": 8,
      "schedule": "uniform",
      "rare_region_probability": 0.2024,
      "rare_region_error": 0.13613999999999998,
      "generated_wilson_95": [
        0.1914933908228418,
        0.21376356215504624
      ],
      "mean_error_l2": 0.03062286301976864,
      "covariance_error_frobenius": 0.7810075221927287,
      "finite_samples": true
    },
    {
      "score_evaluations": 16,
      "schedule": "uniform",
      "rare_region_probability": 0.1758,
      "rare_region_error": 0.10954000000000001,
      "generated_wilson_95": [
        0.16549893520986658,
        0.18659886101134077
      ],
      "mean_error_l2": 0.025831475388408773,
      "covariance_error_frobenius": 0.3758477441878168,
      "finite_samples": true
    },
    {
      "score_evaluations": 32,
      "schedule": "uniform",
      "rare_region_probability": 0.14,
      "rare_region_error": 0.07374000000000001,
      "generated_wilson_95": [
        0.13065811398012073,
        0.1498946517189374
      ],
      "mean_error_l2": 0.022634207503123564,
      "covariance_error_frobenius": 0.17640179634850914,
      "finite_samples": true
    }
  ]
}
```

1. `development_r0.02_s0.8_seed940`: is the dataset used.
2. `reference_rare_region_probability`: the frequency of points belonging to the "rare" region. 
3. `reference_wilson_95`: is the confidence interval of probability (frequency) of rare points. 
4. `latent_rare_weight`:  the weight of component 2 (smallest peak).
5. `rare_region_probability`: the fraction of generated points in region 2 
6. `rare_region_error`: generated minus reference, with its sign (Positive implies over-represented vs negative implies under-represented)
7. `generated_wilson_95`: the CI on the generated probability 
8. `mean_error_l2`: ||mean(gen) − mean(ref)||
9. `covariance_error_frobenius`: ||cov(gen) − cov(ref)||_F  (global spread)
10. `finite_samples`: true if no NaN or inf appears (large Euler steps on a stiff field can diverge)


### datasets

We're given two types of datasets, one in \development and the other in \final i.e, experiment using \development and test hypotheses, explanations on \final. Each case file has its own train array: 6,000 points, used for the learned-score part of the project. 

Each dataset contain the following items (see `manifest.json`):
1. `means`: `[[-0.8,0], [0.8,0], [0,0.8]]` component centres. Component 2 sits above the other two. 
2. `weights`: `[0.49, 0.49, 0.02]` component 2 is always the rare one
3. `base_variance`: 0.1225 (that is, 0.35²) is variance of each component in the true data (t = 0)
4. `terminal_variance`: 16.0 noise level where sampling starts at t = T
5. `reference`: shape 50,000 × 2, draws from the reference mixture, used as ground truth
6. `terminal`: shape 5,000 × 2, draws from the fully noised mixture, with variance 0.1225 + 16 (t = T)

In general the means are `[[-s,0],[s,0],[0,s]]` and the weights are `[(1−r)/2, (1−r)/2, r]`, where r and s vary by case:
development: `r \in {0.02, 0.08}`, `s \in {0.8, 2.0}`, each with seeds 940–942 (12 cases) and final: (r, s) = (0.01, 2.8) and (0.04, 1.4).


Some clarifications about the datasets:
> the `reference` points are 50,000 points drawn from a 2D 3-GMM. "Rare" is computed afterwards by `rare_region()`, MC esimtate of probability acts as ground truth (but has no connection to the terminal points).
> the `terminal` points are 5000 draws from 2D 3-GMM but with mega noise added (x_i ~ 2D 3GMM(\mu, \sigma) + \eps, where \eps ~ N(0, 16), where 16 is terminal variance. By adding \eps, we go straight to final noise distribution"

### How do you like your steak?

![Rare outcomes](results/fig_geometry.png)


### what did I do so far?
see `sweep.py` it essentially runs the same idea as main() from `starter.py` but over many step counts, two schedules and generates error and paired_error. 

It imports functions from `starter.py` (sample, rare_region, wilson) and repeats the loop from main() with these additions:
  1. runs every development case dataset
  2. runs both schedules (uniforma and quadratic)
  3. adds the paired error comparison and the flip counts
  4. writes a CSV, plots and a printed summary table

The grid over which the sampler is run is much greater with `sweep.py`: 4, 8, 16, 32, 64, 128 and 1024 steps. See plot below:

![results](results/sweep_dev.png)

```
Mean error across seeds (generated − reference); [max |z| across seeds]

  schedule = uniform
  weight  sep                 4               8              16              32              64             128            1024
     2%   0.8   +0.1570 [26.7]  +0.1351 [24.2]  +0.1091 [20.6]  +0.0766 [16.1]  +0.0477 [11.2]  +0.0273 [ 7.3]  +0.0030 [ 1.5]
     2%   2.0   +0.1141 [24.5]  +0.0675 [17.5]  +0.0353 [11.4]  +0.0160 [ 6.3]  +0.0056 [ 3.7]  +0.0021 [ 2.8]  -0.0012 [ 1.7]
     8%   0.8   +0.1208 [20.2]  +0.1069 [18.2]  +0.0864 [15.2]  +0.0618 [11.5]  +0.0407 [ 8.2]  +0.0233 [ 4.9]  +0.0031 [ 0.8]
     8%   2.0   +0.0931 [17.9]  +0.0598 [12.6]  +0.0346 [ 8.7]  +0.0190 [ 6.2]  +0.0107 [ 4.3]  +0.0065 [ 3.2]  +0.0039 [ 2.5]

  schedule = quadratic
  weight  sep                 4               8              16              32              64             128            1024
     2%   0.8   +0.1188 [21.7]  +0.0722 [15.3]  +0.0406 [ 9.9]  +0.0217 [ 6.0]  +0.0099 [ 3.3]  +0.0045 [ 1.9]  -0.0000 [ 1.5]
     2%   2.0   +0.0599 [15.9]  +0.0274 [ 9.4]  +0.0112 [ 5.2]  +0.0044 [ 3.4]  +0.0017 [ 2.6]  +0.0000 [ 1.9]  -0.0013 [ 1.7]
     8%   0.8   +0.0942 [16.4]  +0.0593 [11.0]  +0.0340 [ 6.9]  +0.0182 [ 4.0]  +0.0095 [ 2.3]  +0.0049 [ 1.1]  -0.0005 [ 0.3]
     8%   2.0   +0.0581 [12.4]  +0.0321 [ 8.3]  +0.0175 [ 5.8]  +0.0099 [ 4.1]  +0.0065 [ 3.2]  +0.0051 [ 2.8]  +0.0038 [ 2.5]

Mean paired_error across seeds (generated − anchor, same points); [max |z| across seeds]

  schedule = uniform
  weight  sep                 4               8              16              32              64             128            1024
     2%   0.8   +0.1570 [30.6]  +0.1351 [28.3]  +0.1091 [25.0]  +0.0766 [20.8]  +0.0477 [16.2]  +0.0273 [12.5]  +0.0030 [ 4.1]
     2%   2.0   +0.1153 [26.0]  +0.0688 [20.2]  +0.0366 [14.3]  +0.0173 [ 9.7]  +0.0069 [ 6.3]  +0.0033 [ 4.5]  +0.0001 [ 1.0]
     8%   0.8   +0.1213 [26.9]  +0.1074 [25.1]  +0.0869 [22.3]  +0.0623 [18.7]  +0.0412 [15.3]  +0.0237 [11.8]  +0.0036 [ 4.4]
     8%   2.0   +0.0893 [22.9]  +0.0560 [18.1]  +0.0308 [13.3]  +0.0152 [ 9.5]  +0.0069 [ 6.4]  +0.0027 [ 4.1]  +0.0001 [ 1.0]

  schedule = quadratic
  weight  sep                 4               8              16              32              64             128            1024
     2%   0.8   +0.1188 [26.0]  +0.0722 [20.1]  +0.0406 [15.1]  +0.0217 [11.2]  +0.0099 [ 7.5]  +0.0045 [ 4.9]  +0.0000 [ 0.0]
     2%   2.0   +0.0611 [18.7]  +0.0287 [12.6]  +0.0125 [ 8.3]  +0.0057 [ 5.9]  +0.0030 [ 4.1]  +0.0013 [ 2.8]  +0.0000 [ 0.0]
     8%   0.8   +0.0947 [23.4]  +0.0597 [18.2]  +0.0345 [13.8]  +0.0187 [10.7]  +0.0100 [ 8.1]  +0.0053 [ 5.3]  +0.0000 [ 0.0]
     8%   2.0   +0.0543 [17.8]  +0.0283 [12.8]  +0.0137 [ 8.9]  +0.0061 [ 6.1]  +0.0027 [ 4.1]  +0.0013 [ 2.8]  +0.0000 [ 0.0]

```

![results](results/sweep_dev_paired.png)

__what is paired error?__

Paired error is the difference in rare-region frequency between the generated samples and a fine 1024-step quadratic solve (the anchor) started from the same terminal points. Because both start from the same points, sampling noise cancels and only discretization error remains. The reference error instead compares against 50,000 draws from the true mixture, so it measures total error but may be noisier.

The quadratic 1024 entries (+0.0000 [ 0.0]) are zero in the table because that solve is the anchor. 

__flipping into error__

`flips_into_rare` counts the terminal points that land in the rare region after the coarse solve but not after the anchor solve. It is computed in `paired_stats` at [sweep.py:59](src/sweep.py#L59):

```python
'flips_into_rare':   int(np.sum(hit & ~anchor_hit)),
'flips_out_of_rare': int(np.sum(~hit & anchor_hit)),
```

1. Each of the case's 5,000 terminal points is solved twice: with the row's schedule and step count, giving `hit` and  with the anchor (1024 quadratic steps), giving `anchor_hit`. `hit` and `anchor_hit` are each a list of 5,000 True/False values: True means the output point's nearest mean is mean 2 (rare).

2. Every point then falls into one of four cases:

| Coarse solve (`hit`) | Anchor (`anchor_hit`) | Counted as |
|---|---|---|
| rare | rare | no flip |
| not rare | not rare | no flip |
| rare | not rare | flips_into_rare |
| not rare | rare | flips_out_of_rare |

3. `hit & ~anchor_hit` is True only for the third row, and `np.sum` counts those points. The result is a count out of 5,000

The paired error is the net flip count divided by n:
```
paired_error = (flips_into_rare − flips_out_of_rare) / 5000
```

For example, in the first row of `sweep_dev.csv` (2%, separation 0.8, seed 940, 4 uniform steps), `flips_into_rare` = 787 and `flips_out_of_rare` = 0. That gives 787/5000 = +0.1574, which is the paired error in that row.

The two counts show something the paired error alone can't. A paired error near 0 could mean that almost nothing moved, or that many points moved in both directions and cancelled. In sweep_dev.csv you'll see `flips_out_of_rare` is almost always 0, so the paired error counts every flip, and the bias goes one way only which is toward the rare region.

For example consider a point x_5 at the end of coarse and anchor solves:
  - if x_5 is rare in the coarse solve but not in the anchor: that's a flip in. The coarse solver put x_5 into the rare region when it shouldn't have.
  - x_5 is rare in the anchor but not in the coarse solve: that's a flip out. The coarse solver left x_5 out of the rare region when it should have been in.
