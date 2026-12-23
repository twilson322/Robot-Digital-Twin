# Robot Digital Twin

A digital copy of a KUKA KR 300 R2500 ultra industrial robot that predicts the torque of all six motors. It is learned from published measurements, comes with a range for every prediction, and is used to plan a faster motion.

The project is built in three parts:

1. **The physics**: rigid-body dynamics that are linear in the mass parameters, friction that remembers its direction and fades as the robot warms up, and the counterweight spring.
2. **The calibration**: Bayesian calibration with a model of what the twin misses, solved exactly for the linear numbers and with an adaptive Metropolis walk for the rest.
3. **The use**: the fastest swing of the arm that stays within the torques and speeds of the recordings.

Project page, with the twin running live: {siteUrl}

## Results

Scores are for the last recording of the evening, which the twin never saw. Match is R², the score of the published benchmark.

- Average match over six motors: {average}. The worst is motor {worstMotor} with {worst}. The linear model published with the data reaches {published} on average.
- Friction with memory raises the average from {plain} to {remembers}. The warm-up adds a little more, to {warmedUp}.
- The 95% range holds {inRangeLow} to {inRangeHigh} of the measured torques, depending on the motor. While standing still it is too narrow, with only {stillLow} for the worst motor.
- One recording of 6 minutes is enough ({oneRecording}, against {allRecordings} with all {recordings}).
- The ranges of single friction numbers are too narrow. Between two twins built from alternating recordings, {halvesHonest} of the numbers differ by more than two standard errors, where about 5% should. Treating the misses as independent noise gives wider ranges ({halvesSimple}). On a made-up robot the ranges hold {knownHonest} of the true numbers, so the likely reason is friction that changes between recordings.
- Folding the arm shortens a swing of 120° from {coldStretched} s to {coldBest} s on a cold robot.

## Limits

- The faster swing has not been tried on the robot.
- The largest R-hat of the random walks is {agreement}, a little above the usual limit of 1.05.
- The twin has seen one robot, without a load, on one evening. It has no temperature measurement.

## The Measurements

They are not part of this repository. Download `Robot_Identification_Benchmark_With_Raw_Data.rar` from [doi.org/10.26204/data/5](https://doi.org/10.26204/data/5), unpack it, and pass its `raw_data` folder to the studies.

Weigand, Götz, Ulmen and Ruskowski (2022), Dataset and Baseline for an Industrial Robot Identification Benchmark, TU Kaiserslautern, CC BY-SA 4.0. `results/excerpt.json` holds one smoothed minute of it and is shared under the same license.

## Running It

```
pip install -r requirements.txt
python3 -m pytest
python3 scripts/run_study.py <raw_data folder>          # every study, about an hour, or name one
```

Then `python3 tools/export_web_data.py <site page folder> <site projects.json>` writes the page's data and this README from `results/`.

## Layout

- `twin/robot.py`: dynamics of the arm
- `twin/friction.py`, `twin/model.py`: friction, and the full twin of one joint
- `twin/calibrate.py`: calibration and its ranges
- `twin/gears.py`: how far the gearboxes twist
- `twin/swing.py`: planning on the twin
- `tests`: {testCount} automated tests
- `tools`: the page's data export

## References

- Dahl (1968), A solid friction model
- Kennedy and O'Hagan (2001), Bayesian calibration of computer models, Journal of the Royal Statistical Society B
- Haario, Saksman and Tamminen (2001), An adaptive Metropolis algorithm, Bernoulli
