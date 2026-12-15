# Document Transfer-LOG

09.12.2026 - Anton
tested the strategies from exercise3:
    with little noise the movements of the robots were slightly less smooth
    with heavy noise the robots didn't move sensefully, especially the passer couldn't reach the ball

11.12.2026 - Leon (tests)
Added a first version of the test cases for all roles but some tests still give the cameras error.
Some tests for the goalie are not working properly and need some adjusting and further testing.

12.12.2026 - Anton (interceptor)
ex3 interceptor stood still when the ball was missing, Now it keeps driving to its last target.
The interceptor uses -3.5 < x < 3.5. Instead of waiting on a fixed line in the middle it tries to "stick to"/guard the striker:
on the line striker -> ball, 0.4 m in front of the striker, where all direct passing lanes meet.
Cutting a rolling pass is now possible on the whole ball path up to the striker.
In the larger area it meets other robots more often. Crash fouls only count above 1.5 m/s closing speed, so avoid_crashes limits our speed towards nearby robots (1.0 m/s at 0.5 m, 0 at contact) and keeps the sideways part.

14.12.2026 - Anita (ball-filter)
The vanishing prob of the ball lead to stopping the programm, because we never handled a None Type.
If the ball vanishes in the first frame, the linear regression doesnt work, needs to be initilized with 0.0, 0.0, 0.0, 0.0

14.12.20 - Leon (tests)
Solved the bugs that caused a missing camera error, resolved an error that let the ball go outside of the field in many testcases. 

15.12.2026 - Anton (goalie)
Problem: with vision noise the goalie lost almost every 1v1 against our striker (vs_striker test, 8 seeds):
    no noise 8/8 saved, medium noise (10 mm, 4 deg, 15 % vanish) only 1/8 saved and the ball was touched in 1/8.
One-at-a-time noise test (vs_striker, 8 seeds each):
    ball vanish 20 %   -> 8/8 (the ball filter bridges missing frames)
    heading 4 deg      -> 6/8
    robot vanish 20 %  -> 4/8
    position 10 mm     -> 2/8 (main cause)
Causes found:
    1. When the goalie itself was missing from a frame it sent a stop command, in the middle of a save.
       Fix: repeat the last velocity command instead.
    2. The retreat distance used the striker's velocity. In grSim this is a raw two-frame estimate that jumps
       by about 0.8 m/s at 10 mm noise, so the target depth jumped by up to 30 cm every frame.
       Fix: GK_CHARGE_STANDOFF_GAIN = 0.
Result (vs_striker): no noise still 8/8. Medium noise 1/8 -> 2/8 saved, ball touched 1/8 -> 7/8.
    10 mm noise 2/8 -> 3/8 saved, touched 2/8 -> 5/8.
