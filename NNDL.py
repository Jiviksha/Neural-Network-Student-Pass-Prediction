import numpy as np
def sigmoid(x):
    return 1/(1+np.exp(-x))
random_generator=np.random.default_rng(seed=42)
student_count=100
attendance=random_generator.uniform(40,100,student_count)
internal_marks=random_generator.uniform(10,50,student_count)
study_hours=random_generator.uniform(0,8,student_count)
score=0.3*attendance+1.0*internal_marks+4.0*study_hours 
labels=(score+ random_generator.normal(0,5,student_count)>67)
labels=labels.astype(float).reshape(-1,1)
feature_maximums=np.array([100,50,8])
features=np.column_stack([attendance,internal_marks,study_hours])/feature_maximums
train_inputs,test_inputs=features[:80],features[80:]
train_labels,test_labels=labels[:80],labels[80:]
hidden_weights= random_generator.uniform(-1,1,(3,6))
hidden_bias=np.zeros((1,6))
output_weights=random_generator.uniform(-1,1,(6,1))
output_bias=np.zeros((1,1))
learning_rate=1.0
for epoch in range(500):
    hidden_output=sigmoid(train_inputs@hidden_weights+hidden_bias)
    predictions=sigmoid(hidden_output@output_weights+output_bias)
    output_delta=(predictions-train_labels)/len(train_inputs)
    hidden_delta=(output_delta@output_weights.T)*hidden_output*(1-hidden_output)
    output_weights_=learning_rate*hidden_output.T@output_delta
    output_bias_=learning_rate*output_delta.sum(axis=0,keepdims=True)
    hidden_weights_=learning_rate*train_inputs.T@hidden_delta
    hidden_bias_=learning_rate*hidden_delta.sum(axis=0,keepdims=True)
    output_weights_=output_weights_
    output_bias_=output_bias_
    hidden_weights_=hidden_weights_
    hidden_bias_=hidden_bias_
    def pass_probability(inputs):
        return sigmoid(sigmoid(inputs @hidden_weights+hidden_bias)@output_weights+output_bias)
    accuracy=np.mean((pass_probability(test_inputs)>0.5)==test_labels)
    print(f"Test accuracy:{accuracy:.1%}")
    new_student=np.array([[80,32,3]])/feature_maximums
    print(f"Chance of passing:{pass_probability(new_student)[0,0]:.1%}")
