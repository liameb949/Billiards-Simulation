# Billiards-Simulation

# Start by using file pool_game.py
What must be installed:
pip install pygame, matplotlib. 
No data is required from the user. Change the rules in rules.pv if desired. Simpler physics edits such as friction, wall restitution, and pocket difficultly can be changed from the physics and table files.

How to play: The table and ball positions when we generated automatically. This is designed to be a two player game. The player indicator is at the top, and will initially read "open table". Click the board to direct the path of the cue ball, and after speed is selected (box at the bottom), then hit enter to strike with your cue. Players will alternate turns as they would in real life. To stop playing, press escape at any time.

For testing (not required for gameplay): python test_physics.py -- tests the physics to ensure it is realistic.

python make_plots.py  --- creates figures directly from the code
