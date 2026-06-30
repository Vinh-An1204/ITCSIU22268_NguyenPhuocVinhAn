import gradio as gr

from visuals import build_dashboard_ui, get_experiment_options

CUSTOM_CSS = """
body, .gradio-container { 
    background-color: #f8fafc !important; 
    font-family: 'Inter', system-ui, sans-serif !important; 
    color: #0f172a !important; 
}
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

@keyframes fadeIn { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
/* Global light theme + unified font */
body, .gradio-container {
    background: linear-gradient(180deg, #f8fbff 0%, #eef5ff 100%) !important;
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial !important;
    color: #0f172a !important;
    -webkit-font-smoothing:antialiased; -moz-osx-font-smoothing:grayscale;
}

/* Unified heading styles */
h1, h2, h3, h4, h5, h6, .gr-html h1, .gr-html h2, .gr-html h3 {
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial !important;
    color: #0f172a !important;
    margin: 0 0 8px 0;
    line-height: 1.15;
    font-weight: 700;
}
h1 { font-size: 28px; }
h2 { font-size: 22px; }
h3 { font-size: 18px; }

.tab-nav button { font-weight: 600 !important; font-size: 16px !important; padding: 12px 20px !important; }
.tab-nav button.selected { color: #2563eb !important; border-bottom: 3px solid #2563eb !important; }
button.primary { background: linear-gradient(135deg, #60a5fa 0%, #2563eb 100%) !important; color: #ffffff !important; font-weight: 700 !important; border-radius: 12px !important; box-shadow: 0 10px 24px rgba(37, 99, 235, 0.12) !important; }

footer { display: none !important; }
.gr-box, .gr-panel, .gr-form, .gr-html, .gr-accordion { border-color: rgba(37, 99, 235, 0.06) !important; }

/* Toàn bộ UI đồng bộ bo góc 12px */
.gr-box, .gr-panel, .gr-form, .gr-dropdown, .gr-image, .gr-plot, .gr-button, .gr-accordion, .gr-gallery {
    border-radius: 12px !important;
    border: 1px solid #e2e8f0 !important;
    background: #ffffff !important;
    overflow: hidden;
}

.tab-nav button { 
    font-weight: 700 !important; 
    font-size: 14px !important; 
    padding: 10px 20px !important;
    color: #64748b !important;
    border: none !important;
}

.tab-nav button.selected { 
    color: #2563eb !important; 
    border-bottom: 2px solid #2563eb !important;
    background: transparent !important;
}

button.primary { 
    background: #2563eb !important; 
    color: #ffffff !important; 
    font-weight: 700 !important; 
    border: none !important;
    padding: 10px 24px !important;
    transition: background 0.2s ease !important;
}

button.primary:hover {
    background: #1d4ed8 !important;
}

footer { display: none !important; }
.content-section { width: 100%; max-width: 960px; margin: 0 auto; }
"""

with gr.Blocks(css=CUSTOM_CSS, title="Skin Lesion Results") as demo:
    gr.HTML(
        """<div style="text-align:center; padding:24px 0; background:#ffffff; border-bottom:1px solid #e2e8f0; margin-bottom:20px;">
        <div style="font-size:11px; font-weight:800; color:#2563eb; letter-spacing:1.5px; text-transform:uppercase;">Dermoscopy AI · HAM10000</div>
        <div style="font-size:28px; font-weight:800; color:#0f172a; margin-top:4px;">Skin Lesion Classifier</div>
    </div>"""
    )

    with gr.Tab("📊 Comparison Dashboard"):
        with gr.Row():
            experiment_options = get_experiment_options()
            experiment_value = experiment_options[0][1] if experiment_options else None
            experiment_dd = gr.Dropdown(
                choices=experiment_options,
                value=experiment_value,
                label="Experiment Report",
                interactive=True,
            )

        with gr.Row():
            with gr.Column():
                dash_html = gr.HTML()

        with gr.Row():
            with gr.Column(scale=1):
                dash_radar = gr.Plot(show_label=False)
            with gr.Column(scale=1):
                dash_cm = gr.Plot(show_label=False)

        with gr.Row():
            with gr.Column(scale=1):
                dash_loss_s1 = gr.Plot(show_label=False)
            with gr.Column(scale=1):
                dash_loss_s2 = gr.Plot(show_label=False)

        dash_inputs = [experiment_dd]
        dash_outputs = [dash_html, dash_radar, dash_cm, dash_loss_s1, dash_loss_s2]

        demo.load(fn=build_dashboard_ui, inputs=dash_inputs, outputs=dash_outputs)
        experiment_dd.change(fn=build_dashboard_ui, inputs=dash_inputs, outputs=dash_outputs)


if __name__ == "__main__":
    demo.launch(share=True, quiet=False)