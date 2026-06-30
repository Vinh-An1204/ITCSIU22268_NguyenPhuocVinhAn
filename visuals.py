import os
import json
import random
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from config import IMAGE_SIZE, LABELS, LABEL_INFO, RESULTS_DIR


def _results_path() -> Path:
    return Path(RESULTS_DIR)


def list_result_files():
    results_dir = _results_path()
    if not results_dir.exists():
        return []
    return sorted(results_dir.glob("*_results.json"))


def get_experiment_options():
    options = []
    for file_path in list_result_files():
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            label = data.get("exp_name") or data.get("exp_id") or file_path.stem
        except Exception:
            label = file_path.stem
        options.append((label, str(file_path)))
    return options


def load_experiment_data(result_path):
    if result_path is None:
        return None, None

    file_path = Path(result_path)
    if not file_path.exists():
        return None, None

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    metrics = data.get("metrics", {})
    per_class = metrics.get("per_class", {})
    macro = metrics.get("macro_avg") or {}
    if not macro:
        macro = {
            "accuracy": metrics.get("accuracy", 0.0),
            "precision": np.mean([v.get("precision", 0.0) for v in per_class.values()]) if per_class else 0.0,
            "recall": np.mean([v.get("recall", 0.0) for v in per_class.values()]) if per_class else 0.0,
            "f1": metrics.get("macro_f1", 0.0),
            "auc": metrics.get("macro_auc", 0.0),
        }

    if "precision" not in macro:
        macro["precision"] = np.mean([v.get("precision", 0.0) for v in per_class.values()]) if per_class else 0.0
    if "recall" not in macro:
        macro["recall"] = np.mean([v.get("recall", 0.0) for v in per_class.values()]) if per_class else 0.0
    if "f1" not in macro:
        macro["f1"] = metrics.get("macro_f1", 0.0)
    if "auc" not in macro:
        macro["auc"] = metrics.get("macro_auc", 0.0)
    if "accuracy" not in macro:
        macro["accuracy"] = metrics.get("accuracy", 0.0)

    cm = metrics.get("confusion_matrix")
    if cm is not None:
        cm = np.array(cm)

    return data, {"per_class": per_class, "macro": macro, "cm": cm}


def _stage_history(data, stage_key):
    history = data.get(stage_key) or []
    if not history:
        return None
    epochs = [row.get("epoch") for row in history]
    train_loss = [row.get("train_loss") for row in history]
    val_loss = [row.get("val_loss") for row in history]
    return {
        "epochs": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss,
    }

def build_confidence_ranking_html(sorted_data, top_k=7):
    rows = []
    for rank, (lbl, prob) in enumerate(sorted_data[:top_k], start=1):
        rows.append(
            f"""
            <div style='display:flex; align-items:center; gap:12px; padding:10px 14px; margin-bottom:8px; border-radius:12px; background:#f8fafc; border:1px solid #e2e8f0;'>
                <div style='width:24px; height:24px; border-radius:12px; background:#0f172a; color:#fff; display:flex; align-items:center; justify-content:center; font-size:12px; font-weight:700; flex:0 0 auto;'>{rank}</div>
                <div style='flex:1; min-width:0;'>
                    <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;'>
                        <div style='color:#0f172a; font-size:13px; font-weight:700;'>{lbl.upper()}</div>
                        <div style='color:#2563eb; font-size:13px; font-weight:700;'>{prob * 100:.1f}%</div>
                    </div>
                    <div style='height:6px; background:#e2e8f0; border-radius:12px; overflow:hidden;'>
                        <div style='height:100%; width:{prob * 100:.1f}%; background:#2563eb; border-radius:12px;'></div>
                    </div>
                </div>
            </div>
            """
        )

    return f"""
    <div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:20px; height:100%; box-sizing:border-box;'>
        <div style='font-size:15px; font-weight:700; color:#0f172a; margin-bottom:16px;'>Confidence Ranking</div>
        <div style='display:flex; flex-direction:column;'>{''.join(rows)}</div>
    </div>
    """

def get_dashboard_data(protocol_name, model_name):
    proto_key = protocol_name.replace(" ", "")
    file_path = os.path.join(RESULTS_DIR, f"results_{proto_key}_{model_name}.json")
    is_mock = not os.path.exists(file_path)

    if is_mock:
        boost = 0.06 if "B" in protocol_name else 0.0
        macro = {"accuracy": 0.78 + boost, "f1": 0.75 + boost, "auc": 0.90 + boost, "precision": 0.76 + boost, "recall": 0.74 + boost}
        per_class = {l: {"f1": macro["f1"] + random.uniform(-0.04, 0.04), "auc": macro["auc"], "precision": macro["f1"], "recall": macro["f1"], "support": 120} for l in LABELS}
        cm = np.random.randint(5, 25, size=(7, 7))
        np.fill_diagonal(cm, np.random.randint(80, 140, size=7))
    else:
        with open(file_path) as f: 
            data = json.load(f)
        per_class, macro, cm = data["metrics"]["per_class"], data["metrics"]["macro_avg"], np.array(data["metrics"]["confusion_matrix"])
        macro["accuracy"] = data["metrics"]["accuracy"]
        if "precision" not in macro: macro["precision"] = np.mean([per_class[l]["precision"] for l in LABELS])
        if "recall" not in macro: macro["recall"] = np.mean([per_class[l]["recall"] for l in LABELS])
    return per_class, macro, cm, is_mock

def build_loss_curves(history_s1=None, history_s2=None):
    fig_s1 = go.Figure()
    if history_s1:
        fig_s1.add_trace(go.Scatter(x=history_s1["epochs"], y=history_s1["train_loss"], name='Train', line=dict(color='#2563eb', width=2.5)))
        fig_s1.add_trace(go.Scatter(x=history_s1["epochs"], y=history_s1["val_loss"], name='Val', line=dict(color='#94a3b8', width=2, dash='dash')))
    else:
        fig_s1.add_annotation(text="No stage 1 history available", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(color="#64748b", size=13))
    fig_s1.update_layout(
        title=dict(text="Stage 1: GAN Data Augmentation Loss", font=dict(size=13, color='#0f172a')),
        xaxis_title="Epochs", yaxis_title="Loss", template="plotly_white",
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=20, t=50, b=40), height=300
    )

    fig_s2 = go.Figure()
    if history_s2:
        fig_s2.add_trace(go.Scatter(x=history_s2["epochs"], y=history_s2["train_loss"], name='Train', line=dict(color='#2563eb', width=2.5)))
        fig_s2.add_trace(go.Scatter(x=history_s2["epochs"], y=history_s2["val_loss"], name='Val', line=dict(color='#94a3b8', width=2, dash='dash')))
    else:
        fig_s2.add_annotation(text="No stage 2 history available", x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(color="#64748b", size=13))
    fig_s2.update_layout(
        title=dict(text="Stage 2: CBAM Classification Fine-Tuning Loss", font=dict(size=13, color='#0f172a')),
        xaxis_title="Epochs", yaxis_title="Loss", template="plotly_white",
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=20, t=50, b=40), height=300
    )
    
    return fig_s1, fig_s2

def _empty_cm_figure(message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False, font=dict(color="#64748b", size=14))
    fig.update_layout(title="Normalized Confusion Matrix", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=340, margin=dict(l=0, r=0, t=50, b=0))
    return fig


def build_dashboard_ui(result_path):
    data, parsed = load_experiment_data(result_path)
    if not data or not parsed:
        empty_html = """
        <div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:20px; color:#64748b;'>
            No experiment report found in <strong>results/</strong>.
        </div>
        """
        empty_fig = go.Figure()
        return empty_html, _empty_cm_figure("No results available"), _empty_cm_figure("No results available"), empty_fig, empty_fig

    metrics = parsed["macro"]
    per_class = parsed["per_class"]
    cm = parsed["cm"]
    exp_name = data.get("exp_name") or data.get("exp_id") or Path(result_path).stem
    exp_id = data.get("exp_id", "")
    config_items = data.get("config", {})

    comparison_rows = []
    for file_path in list_result_files():
        other_data, other_parsed = load_experiment_data(str(file_path))
        if not other_data or not other_parsed:
            continue
        other_metrics = other_parsed["macro"]
        selected_style = "background:#eff6ff;" if str(file_path) == str(result_path) else ""
        comparison_rows.append(
            f"<tr style='border-bottom:1px solid #e2e8f0; {selected_style}'>"
            f"<td style='padding:10px 8px; font-weight:700; color:#0f172a;'>{other_data.get('exp_name') or other_data.get('exp_id') or file_path.stem}</td>"
            f"<td style='text-align:center; padding:10px 8px;'>{other_metrics['accuracy']:.3f}</td>"
            f"<td style='text-align:center; padding:10px 8px;'>{other_metrics['f1']:.3f}</td>"
            f"<td style='text-align:center; padding:10px 8px;'>{other_metrics['auc']:.3f}</td>"
            f"</tr>"
        )

    comparison_block = ""
    if comparison_rows:
        comparison_block = f"""
        <div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:12px 16px; margin-bottom:18px; overflow-x:auto;'>
            <div style='font-size:15px; font-weight:800; color:#0f172a; margin-bottom:10px;'>Experiment Comparison</div>
            <table style='width:100%; border-collapse:collapse;'>
                <tr style='border-bottom:2px solid #e2e8f0; color:#64748b; font-size:11px; font-weight:700;'>
                    <th style='text-align:left; padding:8px'>EXPERIMENT</th>
                    <th style='padding:8px'>ACCURACY</th>
                    <th style='padding:8px'>MACRO F1</th>
                    <th style='padding:8px'>MACRO AUC</th>
                </tr>
                {''.join(comparison_rows)}
            </table>
        </div>
        """

    rows = "".join([
        f"<tr style='border-bottom:1px solid #e2e8f0; color:#0f172a; font-size:13px;'>"
        f"<td style='padding:12px 8px;'><strong>{label.upper()}</strong></td>"
        f"<td style='text-align:center'>{values.get('f1', 0.0):.3f}</td>"
        f"<td style='text-align:center'>{values.get('auc', 0.0):.3f}</td>"
        f"<td style='text-align:center'>{values.get('precision', 0.0):.3f}</td>"
        f"<td style='text-align:center'>{values.get('recall', 0.0):.3f}</td>"
        f"<td style='text-align:center;color:#64748b'>{values.get('support', 0)}</td>"
        f"</tr>" for label, values in per_class.items()
    ])

    config_badges = "".join([
        f"<span style='display:inline-block; margin:0 8px 8px 0; padding:6px 10px; border-radius:999px; background:#eff6ff; color:#1d4ed8; font-size:12px; font-weight:700;'>{key}: {str(value).lower()}</span>"
        for key, value in config_items.items()
    ])

    summary = f"""
    <div style='display:flex; gap:16px; margin-bottom:20px; flex-wrap:wrap;'>
        {"".join([f'<div style="flex:1; min-width:150px; background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:14px; text-align:center;"><div style="color:#64748b; font-size:11px; font-weight:700; letter-spacing:0.5px;">{k.upper()}</div><div style="color:#2563eb; font-size:22px; font-weight:800; margin-top:4px;">{v:.3f}</div></div>' for k, v in [('Accuracy', metrics['accuracy']), ('Macro F1', metrics['f1']), ('Macro AUC', metrics['auc'])]])}
    </div>
    """

    history_s1 = _stage_history(data, "history_s1")
    history_s2 = _stage_history(data, "history_s2")
    fig_loss_s1, fig_loss_s2 = build_loss_curves(history_s1, history_s2)

    html_out = f"""
    <div style='animation: fadeIn 0.4s;'>
        {comparison_block}
        <h3 style='margin:0 0 8px; font-size:18px; color:#0f172a; font-weight:800;'>{exp_name}</h3>
        <div style='color:#64748b; font-size:13px; margin-bottom:10px;'>Experiment ID: {exp_id or 'N/A'}</div>
        <div style='margin-bottom:14px;'>{config_badges}</div>
        {summary}
        <div style='background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:12px 16px; overflow-x:auto;'>
            <table style='width:100%; border-collapse:collapse;'>
                <tr style='border-bottom:2px solid #e2e8f0; color:#64748b; font-size:11px; font-weight:700;'>
                    <th style='text-align:left; padding:8px'>CLASS</th>
                    <th style='padding:8px'>F1</th>
                    <th style='padding:8px'>AUC</th>
                    <th style='padding:8px'>PRECISION</th>
                    <th style='padding:8px'>RECALL</th>
                    <th style='padding:8px'>SUPPORT</th>
                </tr>
                {rows}
            </table>
        </div>
    </div>
    """

    categories = ['F1-Score', 'AUC', 'Precision', 'Recall', 'Accuracy']
    values = [metrics['f1'], metrics['auc'], metrics['precision'], metrics['recall'], metrics['accuracy']]
    fig_radar = go.Figure(data=go.Scatterpolar(r=values + [values[0]], theta=categories + [categories[0]], fill='toself', fillcolor='rgba(37, 99, 235, 0.1)', line_color='#2563eb'))
    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1], gridcolor='#e2e8f0'), angularaxis=dict(gridcolor='#e2e8f0')), showlegend=False, title="Macro Overview Radar", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=40, r=40, t=50, b=30), height=340)

    if cm is not None:
        cm = np.array(cm, dtype=float)
        row_sum = cm.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        cm_norm = cm / row_sum
        fig_cm = px.imshow(cm_norm, x=[l.upper() for l in LABELS], y=[l.upper() for l in LABELS], color_continuous_scale='Blues', text_auto='.2f', title="Normalized Confusion Matrix")
        fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="True", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', margin=dict(l=0, r=0, t=50, b=0), height=340)
    else:
        fig_cm = _empty_cm_figure("Confusion matrix is not available in this report")

    return html_out, fig_radar, fig_cm, fig_loss_s1, fig_loss_s2