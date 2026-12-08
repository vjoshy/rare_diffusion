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
2. `reference_rare_probability`: the frequency of points belonging to the "rare" region. 
3. `reference_wilson_95`: is the confidence interval of probability (frequency) of rare points. 
4. `latent_rare_weight`:  the weight of component 2 (smallest peak).
5. `rare_region_probability`: the fraction of generated points in region 2 
6. `rare_region_error`: generated minus reference, with its sign (Positive implies over-represented vs negative implies under-represented)
7. `generated_wilson_95`: the CI on the generated probability 
8. `mean_error_l2`: ||mean(gen) − mean(ref)||
9. `covariance_error_frobenius`: ||cov(gen) − cov(ref)||_F  (global spread)
10. `finite_samples`: true if no NaN or inf appears (large Euler steps on a stiff field can diverge)


### datasets

We're given two types of datasets, one in \development and the other in \final. Acts as training and test sets respectively (i.e, experiment using \development and test hypotheses, explanations on \final).
Each dataset contain the following items (see `manifest.json`):

1. `means`: `[[-0.8,0], [0.8,0], [0,0.8]]` component centres. Component 2 sits above the other two. 
2. `weights`: `[0.49, 0.49, 0.02]` component 2 is always the rare one
3. `base_variance`: 0.1225 (that is, 0.35²) is variance of each component in the true data (t = 0)
4. `terminal_variance`: 16.0 noise level where sampling starts at t = T
5. `reference`: shape 50,000 × 2, draws from the reference mixture, used as ground truth
6. `terminal`: shape 5,000 × 2, draws from the fully noised mixture, with variance 0.1225 + 16 (t = T)

Some clarifications about the datasets:
> the `reference` points are simply 50,000 points drawn from a 2D 3-GMM with components from "rare" region labeled. MC esimtate of probability acts as ground truth. 
> the `terminal` points are 5000 draws from 2D 3-GMM but with mega noise added (x_i ~ 2D 3GMM(\mu, \sigma) + \eps, where \eps ~ N(0, 16), where 16 is terminal variance. By adding \eps, we go straight to final noise distribution"

### How do you like your steak?

![Rare outcomes](results/fig_geometry.png)
