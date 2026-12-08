from dash import Dash, dcc, html

from plot_eval_and_text_preds import create_prediction_figures


evaluation_figures, test_figures = create_prediction_figures()

app = Dash(__name__)
app.title = "GridProphet | Demand Forecast"
server = app.server

page_style = {
    "minHeight": "100vh",
    "background": "#f1f5f9",
    "color": "#0f172a",
    "fontFamily": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
    "padding": "32px 5vw 48px",
}
day_card_style = {
    "background": "#ffffff",
    "border": "1px solid #e2e8f0",
    "borderRadius": "14px",
    "boxShadow": "0 8px 24px rgba(15, 23, 42, 0.05)",
    "padding": "16px 16px 8px",
}
day_grid_style = {
    "display": "grid",
    "gridTemplateColumns": "repeat(auto-fit, minmax(min(100%, 380px), 1fr))",
    "gap": "20px",
    "marginTop": "18px",
}


def _format_day(date):
    return f"{date.strftime('%A, %B')} {date.day}, {date.year}"


def _day_cards(days, graph_prefix):
    return [
        html.Article(
            style=day_card_style,
            children=[
                html.H3(
                    _format_day(date),
                    style={"fontSize": "16px", "margin": "0 0 4px"},
                ),
                dcc.Graph(
                    id=f"{graph_prefix}-{date:%Y%m%d}",
                    figure=figure,
                    config={"displaylogo": False, "responsive": True},
                    style={"height": "310px"},
                ),
            ],
        )
        for date, figure in days
    ]

app.layout = html.Main(
    style=page_style,
    children=[
        html.Header(
            style={"maxWidth": "1440px", "margin": "0 auto 28px"},
            children=[
                html.Div(
                    "GRIDPROPHET • TORONTO",
                    style={
                        "fontSize": "12px",
                        "fontWeight": "700",
                        "letterSpacing": "0.12em",
                        "color": "#0f766e",
                        "marginBottom": "10px",
                    },
                ),
                html.H1(
                    "Electricity Demand Forecast",
                    style={
                        "fontSize": "clamp(28px, 4vw, 40px)",
                        "letterSpacing": "-0.03em",
                        "margin": "0",
                    },
                ),
                html.P(
                    "Here are the forecasts the model made for last week and this week's demand respectively",
                    style={
                        "fontSize": "16px",
                        "lineHeight": "1.6",
                        "color": "#64748b",
                        "margin": "10px 0 0",
                    },
                ),
            ],
        ),
        html.Div(
            style={"maxWidth": "1440px", "margin": "0 auto"},
            children=[
                html.Section(
                    style={"marginTop": "40px"},
                    children=[
                        html.Div(
                            style={
                                "display": "flex",
                                "justifyContent": "space-between",
                                "alignItems": "center",
                                "flexWrap": "wrap",
                                "gap": "12px",
                            },
                            children=[
                                html.Div(
                                    children=[
                                        html.H2(
                                            "Evaluation Week",
                                            style={"fontSize": "22px", "margin": "0"},
                                        ),
                                        html.P(
                                            "Actual and predicted hourly demand for each day.",
                                            style={"color": "#64748b", "margin": "6px 0 0"},
                                        ),
                                    ]
                                ),
                                html.Div(
                                    style={
                                        "display": "flex",
                                        "gap": "18px",
                                        "alignItems": "center",
                                        "color": "#475569",
                                    },
                                    children=[
                                        html.Span(
                                            [
                                                html.Span(
                                                    style={
                                                        "display": "inline-block",
                                                        "width": "10px",
                                                        "height": "10px",
                                                        "borderRadius": "50%",
                                                        "background": "#2563eb",
                                                        "marginRight": "7px",
                                                    }
                                                ),
                                                "Actual",
                                            ]
                                        ),
                                        html.Span(
                                            [
                                                html.Span(
                                                    style={
                                                        "display": "inline-block",
                                                        "width": "10px",
                                                        "height": "10px",
                                                        "borderRadius": "50%",
                                                        "background": "#f97316",
                                                        "marginRight": "7px",
                                                    }
                                                ),
                                                "Predicted",
                                            ]
                                        ),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(
                            _day_cards(evaluation_figures, "evaluation-day"),
                            style=day_grid_style,
                        ),
                    ],
                ),
                html.Section(
                    style={"marginTop": "48px"},
                    children=[
                        html.H2(
                            "Current week forecast",
                            style={"fontSize": "22px", "margin": "0"},
                        ),
                        html.P(
                            "Predicted hourly demand for each day.",
                            style={"color": "#64748b", "margin": "6px 0 0"},
                        ),
                        html.Div(
                            _day_cards(test_figures, "test-day"),
                            style=day_grid_style,
                        ),
                    ],
                ),
            ],
        ),
    ],
)


if __name__ == "__main__":
    app.run(debug=False)
