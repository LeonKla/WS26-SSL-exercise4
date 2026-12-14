09.12.2026
tested the strategies from exercise3: 
    with little noise the movements of the robots were slightly less smooth
    with heavy noise the robots didn't move sensefully, especially the passer couldn't reach the ball

11.12.2026 - Leon
Added a first version of the test cases for all roles but some tests still give the cameras error.
Some tests for the goalie are not working properly and need some adjusting and further testing.


14.12.2026
The vanishing prob of the ball lead to stopping the programm, because we never handled a None Type.
If the ball vanishes in the first frame, the linear regression doesnt work, needs to be initilized with 0.0, 0.0, 0.0, 0.0
