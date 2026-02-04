import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import os
import shutil
import tempfile
import zipfile

from typing import Optional

import numpy as np
import torch
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash

from mri_recon.data import stack_slices_to_volume
from mri_recon.data.stack_slices import single_image_to_volume
from mri_recon.models import UNet3D, Classifier3D
from mri_recon.utils.inference import reconstruct_volume, classify_volume
from mri_recon.utils.visualization import save_slice_grid, save_volume_comparison
import json


def load_checkpoint(model: torch.nn.Module, ckpt_path: Optional[str]) -> None:
    if ckpt_path and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state.get("model_state", state))


def create_app(args) -> Flask:
    app = Flask(__name__)
    app.secret_key = "mri-secret"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    recon_model = UNet3D()
    cls_model = Classifier3D(num_classes=args.num_classes)
    load_checkpoint(recon_model, args.checkpoint_recon)
    load_checkpoint(cls_model, args.checkpoint_cls)
    recon_model.to(device)
    cls_model.to(device)

    out_root = os.path.abspath(args.output_root)
    os.makedirs(out_root, exist_ok=True)

    # Resolve class names for display
    if args.class_names:
        class_names = [s.strip() for s in args.class_names.split(',') if s.strip()]
    else:
        class_names = [f"Class {i}" for i in range(args.num_classes)]

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/upload", methods=["POST"]) 
    def upload():
        try:
            if "file" not in request.files:
                flash("No file part")
                return redirect(url_for("index"))
            file = request.files["file"]
            if file.filename == "":
                flash("No selected file")
                return redirect(url_for("index"))
            if not file.filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                flash("Please upload a single 2D MRI image (PNG/JPG/BMP)")
                return redirect(url_for("index"))

            # Save uploaded image to a temp path
            tmp_dir = tempfile.mkdtemp(prefix="mri_upload_")
            img_path = os.path.join(tmp_dir, file.filename)
            file.save(img_path)

            # Convert single 2D image to pseudo-3D volume by repeating along depth
            volume_np: np.ndarray = single_image_to_volume(img_path, depth=16, resize_to=(192, 192), normalize=True)
            volume_t = torch.from_numpy(volume_np[None, None, ...]).float()

            # Reconstruct and classify
            recon_t = reconstruct_volume(recon_model, volume_t, device)
            logits = classify_volume(cls_model, recon_t, device)
            probs = torch.softmax(logits, dim=1).squeeze(0)
            topk_probs, topk_indices = torch.topk(probs, k=min(3, args.num_classes))
            pred_idx = int(topk_indices[0].item())
            pred_label = class_names[pred_idx] if 0 <= pred_idx < len(class_names) else str(pred_idx)
            topk = [(class_names[int(i.item())] if 0 <= int(i.item()) < len(class_names) else str(int(i.item())), float(p.item())) for p, i in zip(topk_probs, topk_indices)]

            # Save visualizations
            case_id = os.path.basename(tmp_dir)
            case_dir = os.path.join(out_root, case_id)
            os.makedirs(case_dir, exist_ok=True)

            save_slice_grid(volume_np, os.path.join(case_dir, "input_grid.png"), title="Input Volume", num_slices=12, enhance_contrast=True)
            recon_np = recon_t.squeeze(0).squeeze(0).numpy()
            save_slice_grid(recon_np, os.path.join(case_dir, "recon_grid.png"), title="Reconstructed Volume", num_slices=12, enhance_contrast=True)
            save_volume_comparison(volume_np, recon_np, os.path.join(case_dir, "comparison.png"), num_slices=8, enhance_contrast=True)

            # Prepare per-slice descriptions for displayed indices
            D = volume_np.shape[0]
            import numpy as _np  # alias to avoid overshadowing
            sel = _np.linspace(0, D - 1, num=min(12, D)).astype(int).tolist()
            def describe(vol):
                out = []
                for z in sel:
                    sl = vol[z]
                    mean = float(sl.mean())
                    std = float(sl.std())
                    p10 = float(_np.percentile(sl, 10))
                    p90 = float(_np.percentile(sl, 90))
                    out.append({"z": int(z), "mean": round(mean, 4), "std": round(std, 4), "p10": round(p10, 4), "p90": round(p90, 4)})
                return out
            meta = {
                "slices_shown": sel,
                "input_desc": describe(volume_np),
                "recon_desc": describe(recon_np),
                "topk": topk,
                "prediction": pred_label,
                "class_names": class_names,
            }
            with open(os.path.join(case_dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f)

            return redirect(url_for("result", case_id=case_id, pred_idx=pred_idx, pred_label=pred_label, topk="|".join([f"{n}:{p:.4f}" for n,p in topk])))
        except Exception as e:
            flash(f"Processing failed: {str(e)}")
            return redirect(url_for("index"))

    # Multi-image upload removed

    # Pair result page removed

    @app.route("/result")
    def result():
        case_id = request.args.get("case_id")
        pred_idx = int(request.args.get("pred_idx", 0))
        pred_label = request.args.get("pred_label", str(pred_idx))
        case_dir = os.path.join(out_root, case_id)
        topk_str = request.args.get("topk", "")
        topk_list = []
        if topk_str:
            for item in topk_str.split('|'):
                if ':' in item:
                    name, prob = item.split(':', 1)
                    try:
                        p = float(prob)
                        topk_list.append((name, f"{p*100:.1f}%"))
                    except Exception:
                        topk_list.append((name, prob))
        # Load per-slice descriptions if available
        input_desc = []
        recon_desc = []
        meta_path = os.path.join(case_dir, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                input_desc = meta.get("input_desc", [])
                recon_desc = meta.get("recon_desc", [])
            except Exception:
                pass
        return render_template(
            "result.html",
            input_grid=url_for("static_file", filename=f"{case_id}/input_grid.png"),
            recon_grid=url_for("static_file", filename=f"{case_id}/recon_grid.png"),
            comparison=url_for("static_file", filename=f"{case_id}/comparison.png"),
            prediction=str(pred_label),
            topk_list=topk_list,
            input_desc=input_desc,
            recon_desc=recon_desc,
            outcome_url=url_for("outcome", case_id=case_id),
        )

    @app.route("/outcome")
    def outcome():
        case_id = request.args.get("case_id")
        case_dir = os.path.join(out_root, case_id)
        meta_path = os.path.join(case_dir, "meta.json")
        pred_label = "N/A"
        topk_list = []
        cls_names = []
        
        def _guidance_for(label: str):
            label_l = (label or "").strip().lower()
            if "alzheimer" in label_l:
                return {
                    "summary": "Alzheimer’s disease is a progressive neurodegenerative disorder affecting memory and cognition.",
                    "lifestyle": [
                        "Regular aerobic exercise (150 min/week)",
                        "Mediterranean/DASH diet, manage blood pressure and diabetes",
                        "Cognitive engagement: puzzles, reading, social interaction",
                        "Sleep hygiene and routine schedules",
                    ],
                    "treatments": [
                        "Cholinesterase inhibitors (donepezil, rivastigmine)",
                        "NMDA receptor antagonist (memantine)",
                        "Risk-factor control: hypertension, diabetes, cholesterol",
                        "Caregiver support and safety planning",
                    ],
                    "symptoms": [
                        "Progressive memory loss, difficulty learning new information",
                        "Language difficulties, disorientation, impaired judgment",
                        "Personality and behavioral changes",
                    ],
                    "risk_factors": [
                        "Advancing age, family history, APOE-ε4 allele",
                        "Cardiovascular risks: hypertension, diabetes, hyperlipidemia",
                    ],
                    "diagnostics": [
                        "Clinical assessment and neuropsychological testing",
                        "MRI/CT to assess atrophy and exclude other causes",
                        "Laboratory tests to rule out reversible etiologies",
                    ],
                    "follow_up": [
                        "Regular cognitive evaluations and medication reviews",
                        "Support for caregivers and home safety assessments",
                    ],
                    "resources": [
                        "Alzheimer’s Association (education and support)",
                        "Local memory clinics and neurology services",
                    ],
                }
            if "parkinson" in label_l:
                return {
                    "summary": "Parkinson’s disease is a movement disorder due to dopamine deficiency, with motor and non-motor symptoms.",
                    "lifestyle": [
                        "Regular physiotherapy and balance training",
                        "Speech and occupational therapy as needed",
                        "Fiber-rich diet and hydration",
                        "Falls prevention and home safety modifications",
                    ],
                    "treatments": [
                        "Levodopa/carbidopa as first-line in many cases",
                        "MAO-B inhibitors, dopamine agonists when appropriate",
                        "Deep Brain Stimulation for selected patients",
                        "Manage non-motor symptoms (sleep, mood, constipation)",
                    ],
                    "symptoms": [
                        "Tremor, bradykinesia, rigidity, postural instability",
                        "Constipation, sleep disturbances, mood changes",
                    ],
                    "risk_factors": [
                        "Advancing age, possible environmental exposures",
                    ],
                    "diagnostics": [
                        "Clinical diagnosis; response to dopaminergic therapy",
                        "MRI to rule out structural causes if atypical",
                    ],
                    "follow_up": [
                        "Medication titration and motor/non-motor symptom tracking",
                        "Rehabilitation: PT/OT/speech therapy as indicated",
                    ],
                    "resources": [
                        "Parkinson’s Foundation (education and support)",
                        "Local movement disorder clinics",
                    ],
                }
            if "control" in label_l or "normal" in label_l:
                return {
                    "summary": "No specific neurodegenerative disorder detected by the model.",
                    "lifestyle": [
                        "Maintain regular exercise and balanced diet",
                        "Routine check-ups and manage vascular risks",
                        "Cognitive and social engagement",
                    ],
                    "treatments": [
                        "No treatment indicated; continue healthy lifestyle",
                    ],
                    "symptoms": [
                        "No characteristic symptoms detected",
                    ],
                    "risk_factors": [
                        "Monitor cardiovascular health and metabolic risks",
                    ],
                    "diagnostics": [
                        "Follow routine health screenings as per age and risk",
                    ],
                    "follow_up": [
                        "Periodic wellness visits and prevention focus",
                    ],
                    "resources": [
                        "Community health resources and preventive care programs",
                    ],
                }
            return {
                "summary": "Outcome class not recognized. Consult a clinician for interpretation.",
                "lifestyle": [
                    "General wellness: exercise, nutrition, sleep",
                ],
                "treatments": [
                    "Clinical evaluation recommended for targeted guidance",
                ],
                "symptoms": [
                    "Nonspecific; clinical correlation required",
                ],
                "risk_factors": [
                    "Undetermined; discuss personal and family history with clinician",
                ],
                "diagnostics": [
                    "Clinical assessment to determine appropriate tests",
                ],
                "follow_up": [
                    "Arrange follow-up with neurology or primary care",
                ],
                "resources": [
                    "Neurology societies and local hospital education portals",
                ],
            }
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                pred_label = meta.get("prediction", pred_label)
                # meta["topk"] is list of [name, prob]
                tk = meta.get("topk", [])
                for item in tk:
                    try:
                        name, prob = item[0], float(item[1])
                        topk_list.append((name, f"{prob*100:.1f}%"))
                    except Exception:
                        pass
                cls_names = meta.get("class_names", [])
            except Exception:
                pass
        guidance = _guidance_for(pred_label)
        return render_template(
            "outcome.html",
            prediction=str(pred_label),
            topk_list=topk_list,
            class_names=cls_names,
            guidance=guidance,
        )

    @app.route('/static/outputs/<path:filename>')
    def static_file(filename):
        return send_from_directory(out_root, filename)

    return app


def ensure_static_mount(output_root: str) -> None:
    # Ensure a symlink-compatible layout under app/static/outputs pointing to output_root.
    # When serving via send_from_directory, we use output_root directly; still ensure parent exists.
    os.makedirs(output_root, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="Flask app for 3D MRI Reconstruction and Screening")
    p.add_argument("--checkpoint_recon", default=None, help="Path to reconstruction checkpoint .pt")
    p.add_argument("--checkpoint_cls", default=None, help="Path to classification checkpoint .pt")
    p.add_argument("--num_classes", type=int, default=3, help="Number of classes for classifier")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--output_root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "static", "outputs")))
    p.add_argument("--class_names", default=None, help="Comma-separated class names, e.g. 'Alzheimer,Parkinson,Control'")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensure_static_mount(args.output_root)
    app = create_app(args)
    app.run(host=args.host, port=args.port, debug=True)


