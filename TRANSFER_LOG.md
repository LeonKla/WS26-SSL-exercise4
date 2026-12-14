09.12.2026
tested the strategies from exercise3: 
    with little noise the movements of the robots were slightly less smooth
    with heavy noise the robots didn't move sensefully, especially the passer couldn't reach the ball

14.12.2026
The vanishing prob of the ball lead to stopping the programm, because we never handled a None Type.
If the ball vanishes in the first frame, the linear regression doesnt work, needs to be initilized with 0.0, 0.0, 0.0, 0.0
