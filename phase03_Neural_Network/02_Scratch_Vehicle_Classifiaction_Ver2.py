import pandas as pd
import numpy as np

class Model:
    def __init__(self, input_size, hidden_size, output_size):
        self.weights_1 = np.random.randn(input_size, hidden_size) * 0.01
        self.weights_2 = np.random.randn(hidden_size, output_size) * 0.01
        self.bias_1 = np.zeros((1, hidden_size))
        self.bias_2 = np.zeros((1, output_size))
        self.dW_1 = np.zeros_like(self.weights_1)
        self.dW_2 = np.zeros_like(self.weights_2)
        self.db_1 = np.zeros_like(self.bias_1)
        self.db_2 = np.zeros_like(self.bias_2)
        self.layer1 = [self.weights_1, self.dW_1, self.bias_1, self.db_1]
        self.layer2 = [self.weights_2, self.dW_2, self.bias_2, self.db_2]
        self.model_parameters = {"layer1": self.layer1, "layer2": self.layer2}

    def softmax(self, matrix):
        max_values = np.max(matrix, axis=1, keepdims=True)
        matrix = matrix - max_values  # For numerical stability
        matrix = np.exp(matrix)
        sum_exp = np.sum(matrix, axis=1, keepdims=True)
        return matrix / sum_exp
    
    def active_function(self, x):
        return np.where(x > 0, x, 0.01 * (np.exp(x) - 1)) # Leaky ReLU

    
    def forward(self, X):
        self.Z_1 = np.dot(X, self.weights_1) + self.bias_1 #shape(N,10)
        self.A_1 = self.active_function(self.Z_1) #shape(N,10)
        self.Z_2 = np.dot(self.A_1, self.weights_2) + self.bias_2 #shape(N,4)
        Y_pred = self.softmax(self.Z_2) #shape(N,4)
        return Y_pred


    def backward(self, Y_pred):
        self.dZ_2 = Y_pred - Y_train #shape(N,4)
        self.dW_2 = np.dot(self.A_1.T, self.dZ_2) / len(self.dZ_2)
        self.db_2 = np.mean(self.dZ_2, axis=0, keepdims=True) #shape (1, 4)
        self.dA_1 = np.dot(self.dZ_2, self.weights_2.T) #shape(N,10)
        self.dZ_1 = self.dA_1 * np.where(self.Z_1 > 0, 1, 0.01 * np.exp(self.Z_1)) #shape(N,10)
        self.dW_1 = np.dot(X_train.T, self.dZ_1) / len(self.dZ_1)
        self.db_1 = np.mean(self.dZ_1, axis=0, keepdims=True) #shape (1, 10)
        self.layer1[:] = [self.weights_1, self.dW_1, self.bias_1, self.db_1]
        self.layer2[:] = [self.weights_2, self.dW_2, self.bias_2, self.db_2]



class Optimizer:
    def __init__(self, parameters, n_1 = 10, n_2 = 10):
        self.tau = 0.31
        self.n_min_1 = 0.7
        self.n_min_2 = 0.7
        self.n_1 = n_1
        self.n_2 = n_2
        self.optimzer_counter = 0
        self.q_t_1 = 0
        self.q_t_2 = 0

        self.layer1 = parameters["layer1"]
        self.layer2 = parameters["layer2"]

        self.pre_W_1 = None
        self.pre_W_2 = None
        self.pre_gradient_W_1 = None
        self.pre_gradient_W_2 = None
        self.pre_Loss = None
        self.pre_LR_1 = None
        self.pre_LR_2 = None
        self.pre_pre_LR_1 = None
        self.pre_pre_LR_2 = None
        self.pre_E_1 = None
        self.pre_E_2 = None
    
    def step(self,loss):
        if self.optimzer_counter > 0:
            if self.pre_W_1 is not None:
                self.delta_W_1 = self.layer1[0] - self.pre_W_1
            if self.pre_W_2 is not None:
                self.delta_W_2 = self.layer2[0] - self.pre_W_2
            if self.pre_gradient_W_1 is not None:
                self.delta_gradient_W_1 = self.layer1[1] - self.pre_gradient_W_1
            if self.pre_gradient_W_2 is not None:
                self.delta_gradient_W_2 = self.layer2[1] - self.pre_gradient_W_2

            if self.pre_Loss is not None:
                self.r_L = (-loss + self.pre_Loss) / self.pre_Loss
                self.k_1 = np.dot(self.delta_W_1.flatten(), self.delta_gradient_W_1.flatten()) / np.linalg.norm(self.delta_W_1)**2
                self.k_2 = np.dot(self.delta_W_2.flatten(), self.delta_gradient_W_2.flatten()) / np.linalg.norm(self.delta_W_2)**2
                self.r_seta_1 = np.linalg.norm(self.delta_W_1) / (np.linalg.norm(self.pre_W_1) + 1e-8)
                self.r_seta_2 = np.linalg.norm(self.delta_W_2) / (np.linalg.norm(self.pre_W_2) + 1e-8)
                self.Efficent_1 = self.r_L/ (self.r_seta_1 + 1e-8)
                self.Efficent_2 = self.r_L/ (self.r_seta_2 + 1e-8)

            if self.optimzer_counter > 1:
                self.delta_n_1 = np.log(self.pre_LR_1) - np.log(self.pre_pre_LR_1) if self.pre_pre_LR_1 is not None else 0
                self.delta_n_2 = np.log(self.pre_LR_2) - np.log(self.pre_pre_LR_2) if self.pre_pre_LR_2 is not None else 0
                self.direction_1 = np.sign(self.delta_n_1)
                self.direction_2 = np.sign(self.delta_n_2)

            if self.pre_E_1 is not None and self.pre_E_2 is not None:
                self.delta_E_1 = self.Efficent_1 - self.pre_E_1
                self.delta_E_2 = self.Efficent_2 - self.pre_E_2
                if (abs(self.Efficent_1) + abs(self.pre_E_1)) > 1e-8:
                    self.q_t_1 = self.direction_1 * self.delta_E_1 / ((abs(self.Efficent_1) + abs(self.pre_E_1)) + 1e-8)
                if (abs(self.Efficent_2) + abs(self.pre_E_2)) > 1e-8:
                    self.q_t_2 = self.direction_2 * self.delta_E_2 / ((abs(self.Efficent_2) + abs(self.pre_E_2)) + 1e-8)

            self.__update_group()
            self.__update_history(loss)
            self.optimzer_counter += 1

            return self.actual_n_1, self.actual_n_2


        else:
            self.pre_W_1 = self.layer1[0].copy()
            self.pre_W_2 = self.layer2[0].copy()
            self.pre_gradient_W_1 = self.layer1[1].copy()
            self.pre_gradient_W_2 = self.layer2[1].copy()
            self.pre_Loss = loss
            self.pre_LR_1 = self.n_1
            self.pre_LR_2 = self.n_2
            self.optimzer_counter += 1  

            return self.n_1, self.n_2


    def __update_group(self):
        if self.r_L > 0 and self.Efficent_1 > 0.005:   
            proposal_n_1 = self.n_1 * 1.05 ** self.q_t_1
        elif self.r_L < 0 and self.Efficent_1 < -0.01:
            proposal_n_1 = self.n_1 * self.n_min_1
        else:
            proposal_n_1 = self.n_1
        if self.r_L > 0 and self.Efficent_2 > 0.005:
            proposal_n_2 = self.n_2 * 1.05 ** self.q_t_2
        elif self.r_L < 0 and self.Efficent_2 < -0.01:
            proposal_n_2 = self.n_2 * self.n_min_2
        else:
            proposal_n_2 = self.n_2

        cur_1 = 2/self.k_1 * 0.5  if self.k_1 > 0 else float("inf")
        cur_2 = 2/self.k_2 * 0.5  if self.k_2 > 0 else float("inf")

        r_U_1 = self.n_1 * np.linalg.norm(self.layer1[1]) / (np.linalg.norm(self.layer1[0])+1e-8)
        r_U_2 = self.n_2 * np.linalg.norm(self.layer2[1]) / (np.linalg.norm(self.layer2[0])+1e-8)

        n_update_1 = self.tau * (np.linalg.norm(self.layer1[0])+1e-8) / (np.linalg.norm(self.layer1[1])+1e-8)
        n_update_2 = self.tau * (np.linalg.norm(self.layer2[0])+1e-8) / (np.linalg.norm(self.layer2[1])+1e-8)

        s_1 = min(1, n_update_1/proposal_n_1, cur_1/proposal_n_1)
        s_2 = min(1, n_update_2/proposal_n_2, cur_2/proposal_n_2)

        self.actual_n_1 = min(proposal_n_1, n_update_1, cur_1)
        self.actual_n_2 = min(proposal_n_2, n_update_2, cur_2)

        if s_1 < 1:
            self.n_1 = self.n_1
        else:
            self.n_1 = proposal_n_1
        if s_2 < 1:
            self.n_2 = self.n_2
        else:
            self.n_2 = proposal_n_2

    def __update_history(self,loss):
        self.pre_W_1 = self.layer1[0].copy()
        self.pre_W_2 = self.layer2[0].copy()
        self.pre_gradient_W_1 = self.layer1[1].copy()
        self.pre_gradient_W_2 = self.layer2[1].copy()
        self.pre_Loss = loss.copy()
        self.pre_pre_LR_1 = self.pre_LR_1
        self.pre_pre_LR_2 = self.pre_LR_2
        self.pre_LR_1 = self.actual_n_1
        self.pre_LR_2 = self.actual_n_2
        self.pre_E_1 = self.Efficent_1
        self.pre_E_2 = self.Efficent_2



class Trainer:
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
    def loss_function(self, y_pred_matrix, y_true):
        y_pred = np.clip(y_pred_matrix, 1e-15, 1 - 1e-15)  # Avoid log(0)
        return np.mean(-np.sum(y_true * np.log(y_pred), axis=1))

    def train(self, X_train, Y_train, epochs):
        for epoch in range(epochs):
            Y_pred = self.model.forward(X_train)
            loss = self.loss_function(Y_pred, Y_train)
            self.model.backward(Y_pred)
            learning_rate_1, learning_rate_2 = self.optimizer.step(loss)

            # Update weights and biases
            self.model.weights_1 -= learning_rate_1 * self.model.dW_1
            self.model.bias_1 -= learning_rate_1 * self.model.db_1
            self.model.weights_2 -= learning_rate_2 * self.model.dW_2
            self.model.bias_2 -= learning_rate_2 * self.model.db_2

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.4f}, Learning Rate Layer 1: {learning_rate_1:.6f}, Learning Rate Layer 2: {learning_rate_2:.6f}")

    def evaluate(self, X_test, Y_test):
        Y_pred = self.model.forward(X_test)
        loss = self.loss_function(Y_pred, Y_test)
        accuracy = np.mean(np.argmax(Y_pred, axis=1) == np.argmax(Y_test, axis=1))
        print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")



data = pd.read_csv("C:\\Users\\옥유준\\fata-viam-invenient\\phase03_Neural_Network\\vehicle.csv")

X = data[['COMPACTNESS', 'CIRCULARITY', 'DISTANCE CIRCULARITY', 'RADIUS RATIO', 'PR AXIS ASPECT RATIO', 'MAX LENGTH ASPECT RATIO', 'SCATTER RATIO', 'ELONGATEDNESS', 'PR AXISRECTANGULAR', 'LENGTHRECTANGULAR', 'MAJORVARIANCE', 'MINORVARIANCE', 'GYRATIONRADIUS', 'MAJORSKEWNESS', 'MINORSKEWNESS', 'MINORKURTOSIS', 'MAJORKURTOSIS', 'HOLLOWS RATIO']].to_numpy()
Y = data['target'].map({1: 0, 2: 1, 3: 2, 4: 3}).to_numpy()
Y = pd.get_dummies(Y).to_numpy()

np.random.seed(42)
indices = np.random.permutation(len(X))
split_index = int(len(X) * 0.8)

train_indices = indices[:split_index]
test_indices = indices[split_index:]

mean = np.mean(X[train_indices], axis=0)
std = np.std(X[train_indices], axis=0)
X = (X - mean) / std  # Standardize the features

X_train, X_test = X[train_indices], X[test_indices] #shape(N,18)
Y_train, Y_test = Y[train_indices], Y[test_indices]

model = Model(input_size=18, hidden_size=10, output_size=4)
optimizer = Optimizer(model.model_parameters, n_1=10, n_2=10)
trainer = Trainer(model, optimizer)
trainer.train(X_train, Y_train, epochs=100)
trainer.evaluate(X_test, Y_test)