# Robot Digital Twin

A digital copy of a KUKA KR 300 R2500 ultra industrial robot that predicts the torque of all six motors. It is learned from published measurements, comes with a range for every prediction, and is used to plan a faster motion.

The project is built in four parts:

1. **The physics**: rigid-body dynamics that are linear in the mass parameters, friction that remembers its direction and fades as the robot warms up, and the counterweight spring.
2. **The calibration**: Bayesian calibration with a model of what the twin misses, solved exactly for the linear numbers and with an adaptive Metropolis walk for the rest.
3. **The use**: the fastest swing of the arm that stays within the torques and speeds of the recordings.
4. **The trial**: the same arm in Gazebo, with elastic gearboxes and the learned friction, where many slightly different robots try that swing.

Project page, with the twin running live: {siteUrl}

## Results

Scores are for the last recording of the evening, which the twin never saw. Match is R², the score of the published benchmark.

- Average match over six motors: {average}. The worst is motor {worstMotor} with {worst}. The linear model published with the data reaches {published} on average.
- Friction with memory raises the average from {plain} to {remembers}. The warm-up adds a little more, to {warmedUp}.
- The 95% range holds {inRangeLow} to {inRangeHigh} of the measured torques, depending on the motor. While standing still, the lowest value is {stillLow}. Without widening the ranges to the worst recording left out of the fit, it would be {stillNarrow}.
- One recording of 6 minutes is enough ({oneRecording}, against {allRecordings} with all {recordings}).
- Between two twins built from alternating recordings, {halvesChanging} of the friction numbers differ by more than two standard errors. Without allowing for changes between recordings it is {halvesSteady}. On a made-up robot the ranges hold {knownChanging} of the true numbers.
- Folding the arm shortens a swing of 120° from {coldStretched} s to {coldBest} s on a cold robot.
- In Gazebo, {gazeboTries} robots with different friction tried the planned swing. The largest angle error was {gazeboFeedback}° with feedback alone and {gazeboTwin}° with the twin's torque added. The hardest working motor used {gazeboUse} of its limit. Gazebo's dynamics and the twin's agree within {gazeboPhysics} of the torque.

## Limits

- The faster swing has been tried in Gazebo, not on the machine.
- The wrist gearboxes in Gazebo have an assumed stiffness, because the robot has no second encoder there. Motor torques fix the link masses only up to one common factor, which is set with a usual gear ratio and cancels out of the motion.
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

The trial needs Gazebo Harmonic with its Python bindings (`python3-gz-sim8`):

```
python3 -m gazebo.run_swings
```

Then `python3 tools/export_web_data.py <site page folder> <site projects.json>` writes the page's data and this README from `results/`.

## Layout

- `twin/robot.py`: dynamics of the arm
- `twin/friction.py`, `twin/model.py`: friction, and the full twin of one joint
- `twin/calibrate.py`: calibration and its ranges
- `twin/gears.py`: how far the gearboxes twist
- `twin/swing.py`: planning on the twin
- `twin/masses.py`: link masses that a robot could have, for the simulation
- `gazebo`: the arm as a Gazebo world, its motors, and the trial
- `tests`: {testCount} automated tests
- `tools`: the page's data export

## References

- Dahl (1968), A solid friction model
- Kennedy and O'Hagan (2001), Bayesian calibration of computer models, Journal of the Royal Statistical Society B
- Haario, Saksman and Tamminen (2001), An adaptive Metropolis algorithm, Bernoulli
- Wensing, Kim and Slotine (2018), Linear matrix inequalities for physically consistent inertial parameter identification, IEEE Robotics and Automation Letters
