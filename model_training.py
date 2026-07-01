import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Hardcoded data instead of relying on dataset.csv
data = {
    'Certificate': [2, 4, 3, 5, 1, 6, 3, 2, 4, 1, 5, 3, 2, 6, 4],
    'Experience': [3, 1, 5, 7, 2, 8, 3, 4, 6, 1, 5, 4, 2, 6, 3],
    'Resume Score': [65, 70, 80, 90, 55, 95, 72, 68, 85, 50, 82, 74, 60, 88, 75]
}
df = pd.DataFrame(data)

# Extract features and target
X1 = df['Certificate']
X2 = df['Experience']
Y = df['Resume Score']

# Combine features into a single matrix
X = np.column_stack((X1, X2))

# Initialize and train the model
model = LinearRegression()
model.fit(X, Y)

# Create a meshgrid for plotting the regression plane
x1_range = np.linspace(X1.min(), X1.max(), 10)
x2_range = np.linspace(X2.min(), X2.max(), 10)
X1_grid, X2_grid = np.meshgrid(x1_range, x2_range)

# Predict values for the grid
Y_pred_grid = model.predict(np.column_stack((X1_grid.ravel(), X2_grid.ravel())))
Y_pred_grid = Y_pred_grid.reshape(X1_grid.shape)

# Example Prediction
test_c = int(X1.mean())
test_e = int(X2.mean())
predicted_score = model.predict([[test_c, test_e]])[0]

# Plotting
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')

# Scatter plot for actual data
ax.scatter(X1, X2, Y, color='red', s=50, label='Actual Data')

# Surface plot for the prediction plane
ax.plot_surface(X1_grid, X2_grid, Y_pred_grid, alpha=0.4, cmap='viridis')

# Plot the specific prediction point (large blue circle)
ax.scatter([test_c], [test_e], [predicted_score], color='blue', s=250, label='Prediction')

# Labels and title
ax.set_xlabel("Certificate (X1)")
ax.set_ylabel("Experience (X2)")
ax.set_zlabel("Resume Score (Y)")
ax.set_title(f"Multiple Linear Regression\nPrediction for Cert={test_c}, Exp={test_e} is Score={predicted_score:.2f}")

plt.legend()
plt.show()
