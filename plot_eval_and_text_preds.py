from pathlib import Path

import pandas as pd
import plotly.express as px


PREDICTIONS_DIR = Path(__file__).resolve().parent / "predictions"


def _demand_range(values):
    minimum = float(values.min())
    maximum = float(values.max())
    padding = max((maximum - minimum) * 0.08, abs(maximum) * 0.01, 1)
    return [minimum - padding, maximum + padding]


def _style_day_figure(figure, hourly_data, show_legend):
    figure.update_traces(line={"width": 2.5})
    figure.update_layout(
        template="plotly_white",
        height=310,
        margin={"l": 62, "r": 18, "t": 18, "b": 52},
        font={
            "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": "#334155",
        },
        hovermode="x unified",
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
    )
    figure.update_xaxes(
        title_text="Hour of day",
        tickmode="linear",
        tick0=0,
        dtick=4,
        range=[-0.5, 23.5],
        showgrid=True,
        gridcolor="#e2e8f0",
    )
    figure.update_yaxes(
        title_text="Demand (kWh)",
        range=_demand_range(hourly_data["Demand"]),
        tickformat=",.0f",
        showgrid=True,
        gridcolor="#e2e8f0",
        zeroline=False,
    )
    return figure


def create_prediction_figures():
    evaluation_data = pd.read_csv(
        PREDICTIONS_DIR / "evaluation_week.csv",
        parse_dates=["Date"],
    )
    test_data = pd.read_csv(
        PREDICTIONS_DIR / "test_week.csv",
        parse_dates=["Date"],
    )

    evaluation_figures = []
    for day, hourly_data in evaluation_data.groupby("Date", sort=True):
        plot_data = (
            hourly_data[["Hour", "Toronto_Actual", "Toronto_Predicted"]]
            .melt(
                id_vars=["Hour"],
                value_vars=["Toronto_Actual", "Toronto_Predicted"],
                var_name="Series",
                value_name="Demand",
            )
            .replace(
                {
                    "Series": {
                        "Toronto_Actual": "Actual",
                        "Toronto_Predicted": "Predicted",
                    }
                }
            )
        )
        figure = px.line(
            plot_data,
            x="Hour",
            y="Demand",
            color="Series",
            color_discrete_map={"Actual": "#2563eb", "Predicted": "#f97316"},
        )
        _style_day_figure(figure, plot_data, show_legend=False)
        evaluation_figures.append((day, figure))

    test_figures = []
    for day, hourly_data in test_data.groupby("Date", sort=True):
        plot_data = hourly_data[["Hour", "Toronto_Predicted"]].rename(
            columns={"Toronto_Predicted": "Demand"}
        )
        figure = px.line(
            plot_data,
            x="Hour",
            y="Demand",
            color_discrete_sequence=["#0f766e"],
        )
        _style_day_figure(figure, plot_data, show_legend=False)
        test_figures.append((day, figure))

    return evaluation_figures, test_figures
