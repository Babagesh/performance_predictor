import pandas
import matplotlib
import os
import numpy
import matplotlib.pyplot as plt
import sys 

# Get transposition of model matrix
def transpose(matrix):
    numpy_matrix = numpy.array(matrix)
    transposed_matrix = numpy.transpose(numpy_matrix)
    return transposed_matrix.tolist()

# Get inverse of model matrix
def inverse(matrix):
    numpy_matrix = numpy.array(matrix)
    inverse_matrix = numpy.linalg.inv(numpy_matrix)
    return inverse_matrix.tolist()

# Matrix multiplacation
def matrix_multiplication(X, Y):
    numpy_matrixX = numpy.array(X)
    numpy_matrixY = numpy.array(Y)
    result = numpy.matmul(numpy_matrixX, numpy_matrixY)
    return result.tolist()


# B = (X^T * X)^-1(X^T)y
# Return coeffecient matrix
def OLS(X, Y):
    X_T = transpose(X)
    XTX = matrix_multiplication(X_T, X)
    XTX_inv = inverse(XTX)
    XTY = matrix_multiplication(X_T, Y)
    beta = matrix_multiplication(XTX_inv,XTY)
    return beta

# Get location of script 
script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "Student_Performance.csv")
data = pandas.read_csv(file_path) # Read csv file

data['Extracurricular Activities'] = data['Extracurricular Activities'].map({'Yes': 1, 'No': 0}) # Change it to numeric identifier
X = data.iloc[:, :-1].values.tolist() 
y = data.iloc[:, -1:].values.tolist()

model_matrix = []
for row in X:
    model_matrix.append([1] + row) # Add the columns of 1's in the model matrix's first column

beta_coeffecients = OLS(model_matrix, y)

# Now we that we have the beta coeffecients we can create our multi-regression equation
print("Linear Regression Model")
# Flatten the beta coefficients list for easier printing
formatted_coeffecients = [item[0] for item in beta_coeffecients] 

print(f"Y = {formatted_coeffecients[0]:.2f} + ", end = "")
index = 1
for coeff in formatted_coeffecients[1:]: 
    print(f"{coeff:.2f}*X{index} + ", end = "")
    index += 1
print("\b\b ")
print("X1 = Hours Studied")
print("X2 = Previous Scores")
print("X3 = Extracurricular Activities")
print("X4 = Sleep Hours")
print("X5 = Sample Question Papers Practiced")
sys.stdout.flush()

# Calculate predicted y values:  y = B(x) + E
y_pred = matrix_multiplication(model_matrix, beta_coeffecients)

# Format the lists for plotting
y_actual_formatted = [item[0] for item in y]
y_pred_formatted = [item[0] for item in y_pred]

# Plot the figure
plt.figure(figsize=(10, 10))
plt.scatter(y_actual_formatted, y_pred_formatted, alpha=0.6, label='Actual vs. Predicted')

# Line for perfect prediction (y=x)
min_val = min(min(y_actual_formatted), min(y_pred_formatted))
max_val = max(max(y_actual_formatted), max(y_pred_formatted))
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction Line')

plt.title('Actual vs. Predicted Performance Index')
plt.xlabel('Actual Performance Index')
plt.ylabel('Predicted Performance Index')
plt.legend()
plt.grid(True)
plt.show() # This will still block until the plot is closed

