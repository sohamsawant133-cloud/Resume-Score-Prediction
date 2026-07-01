from flask import Flask, render_template_string, request
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objs as go
import plotly.utils
import json

app = Flask(__name__)

# Hardcoded data instead of relying on dataset.csv
data = {
    'Certificate': [2, 4, 3, 5, 1, 6, 3, 2, 4, 1, 5, 3, 2, 6, 4],
    'Experience': [3, 1, 5, 7, 2, 8, 3, 4, 6, 1, 5, 4, 2, 6, 3],
    'Resume Score': [65, 70, 80, 90, 55, 95, 72, 68, 85, 50, 82, 74, 60, 88, 75]
}
df = pd.DataFrame(data)

X1 = df['Certificate']
X2 = df['Experience']
Y = df['Resume Score']
X = np.column_stack((X1, X2))

model = LinearRegression()
model.fit(X, Y)

max_c = int(X1.max())
max_e = int(X2.max())

@app.route("/", methods=["GET", "POST"])
def index():
    # Read template dynamically so changes in index.html reflect immediately
    with open("index.html", "r") as f:
        template = f.read()

    c_val = float(X1.mean())
    e_val = float(X2.mean())
    prediction = None

    if request.method == "POST":
        c_val = float(request.form.get("certificate", c_val))
        e_val = float(request.form.get("experience", e_val))
        
        # Predict
        pred = model.predict([[c_val, e_val]])
        prediction = pred[0]

    # Create meshgrid for plot
    x1_range = np.linspace(X1.min(), X1.max(), 10)
    x2_range = np.linspace(X2.min(), X2.max(), 10)
    X1_grid, X2_grid = np.meshgrid(x1_range, x2_range)
    Y_pred_grid = model.predict(np.column_stack((X1_grid.ravel(), X2_grid.ravel())))
    Y_pred_grid = Y_pred_grid.reshape(X1_grid.shape)

    # Create Plotly figure
    fig = go.Figure()

    # Actual data scatter
    fig.add_trace(go.Scatter3d(
        x=X1.tolist(), y=X2.tolist(), z=Y.tolist(),
        mode='markers',
        marker=dict(size=8, color='red'),
        name='Actual Data'
    ))

    # Prediction surface
    fig.add_trace(go.Surface(
        x=x1_range, y=x2_range, z=Y_pred_grid,
        opacity=0.3,
        colorscale='Viridis',
        name='Regression Plane',
        showscale=False
    ))

    if prediction is not None:
        # Add a prominent point for the prediction matching the reference image
        fig.add_trace(go.Scatter3d(
            x=[c_val], y=[e_val], z=[prediction],
            mode='markers',
            marker=dict(
                size=15, 
                color='blue', 
                symbol='circle'
            ),
            name='Prediction'
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title="Certificates",
            yaxis_title="Experience",
            zaxis_title="Score"
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )

    graphJSON = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)

    return render_template_string(template, 
                                  c_val=c_val, 
                                  e_val=e_val, 
                                  max_c=max_c, 
                                  max_e=max_e, 
                                  prediction=prediction, 
                                  graphJSON=graphJSON)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
