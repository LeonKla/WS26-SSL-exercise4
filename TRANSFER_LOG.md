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
There is no angular velocity and infrared anymore
