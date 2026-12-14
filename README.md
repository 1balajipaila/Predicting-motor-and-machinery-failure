# Predicting-motor-and-machinery-failure
A deep learning model for multi-label machinery fault prediction across a six-motor system. It takes (100, 18) time-series windows tracking position,temperature,voltage for each motor and passes them through 1DConvolutions,Max Pooling,Bidirectional LSTM,Attention layer to output independent failure probabilities for all motors via a sigmoid layer.
