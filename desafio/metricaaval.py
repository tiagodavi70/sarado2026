import numpy as np
from sklearn.metrics import mean_squared_error

def calcularPontuacao(y_true, y_pred, beta=0.5):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    relative_error = np.abs(y_true - y_pred) / np.maximum(
        np.abs(y_true), 1e-12
    )

    precision = 100 * np.mean(relative_error <= 0.10)

    t_eol = len(y_true) - 1
    violations = np.where(relative_error > 0.20)[0]

    if t_eol == 0:
        ph = 0.0
    elif len(violations) == 0:
        ph = 1.0
    else:
        t_alpha = violations[0]
        ph = np.clip((t_eol - t_alpha) / t_eol, 0, 1)

    a = 4443.76
    b = 1.53
    c = 4443.76

    rmse_norm = a / (rmse**b + c)
    precision_norm = a / (precision**b + c)

    final_score = (
        precision_norm + rmse_norm + beta * ph
    ) / (2 + beta)

    return {
        "RMSE": rmse,
        "Precision": precision,
        "PH": ph,
        "Normalized_RMSE": rmse_norm,
        "Normalized_Precision": precision_norm,
        "Normalized_PH": ph,
        "Final_Score": final_score
    }
