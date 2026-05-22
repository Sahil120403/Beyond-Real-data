import io
import os
import runpy
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import pandas as pd
import streamlit as st


# =========================================================
# CONFIG
# =========================================================
st.set_page_config(
    page_title="Synthetic Data Major Project Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_DIR = Path(__file__).resolve().parents[2]


# =========================================================
# STYLING
# =========================================================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
    }
    .title-box {
        padding: 1.2rem 1.4rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        margin-bottom: 1rem;
    }
    .metric-card {
        padding: 14px;
        border-radius: 16px;
        background: #111827;
        border: 1px solid #374151;
        text-align: center;
        min-height: 95px;
    }
    .metric-title {
        font-size: 14px;
        color: #cbd5e1;
    }
    .metric-value {
        font-size: 30px;
        font-weight: 700;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPERS
# =========================================================
def p(rel_path: str) -> Path:
    return PROJECT_DIR / rel_path


def read_csv_safe(rel_path: str):
    fp = p(rel_path)
    if fp.exists():
        return pd.read_csv(fp)
    return None


def count_images(rel_folder: str) -> int:
    folder = p(rel_folder)
    if not folder.exists():
        return 0
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sum(1 for f in folder.iterdir() if f.is_file() and f.suffix.lower() in exts)


def list_images(rel_folder: str, limit: int = 4):
    folder = p(rel_folder)
    if not folder.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in exts]
    return sorted(files)[:limit]


def cleanup_before_run(script_rel_path: str):
    if script_rel_path == "src/synth/generate_ctgan_tabular.py":
        for rel in [
            "outputs/models/ctgan_metadata.json",
            "outputs/models/ctgan_synthesizer.pkl",
        ]:
            fp = p(rel)
            try:
                if fp.exists():
                    fp.unlink()
            except Exception:
                pass


def run_python_script(script_rel_path: str):
    script_path = p(script_rel_path)

    if not script_path.exists():
        return False, f"Script not found: {script_rel_path}"

    cleanup_before_run(script_rel_path)

    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    old_cwd = os.getcwd()

    try:
        os.chdir(PROJECT_DIR)
        with redirect_stdout(stdout_buffer), redirect_stderr(stderr_buffer):
            runpy.run_path(str(script_path), run_name="__main__")

        out = stdout_buffer.getvalue().strip()
        err = stderr_buffer.getvalue().strip()

        final_text = out if out else "Script completed successfully."
        if err:
            final_text += "\n\n" + err

        return True, final_text

    except Exception:
        out = stdout_buffer.getvalue().strip()
        err = traceback.format_exc()
        final_text = (out + "\n\n" + err).strip()
        return False, final_text

    finally:
        os.chdir(old_cwd)


def metric_card(title: str, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_result(title: str, ok: bool, output: str):
    st.markdown(f"**{title}**")
    st.code(output if output else "No output", language="text")
    if ok:
        st.success("Completed")
    else:
        st.error("Failed")


def action_button(label: str, script_rel_path: str, key: str):
    if st.button(label, key=key, use_container_width=True):
        with st.spinner(f"Running {label}..."):
            ok, output = run_python_script(script_rel_path)
        show_result(f"{label} Log", ok, output)


def combined_action(label: str, actions: list, key: str):
    if st.button(label, key=key, use_container_width=True):
        all_ok = True
        for display_name, script_rel_path in actions:
            with st.spinner(f"Running {display_name}..."):
                ok, output = run_python_script(script_rel_path)
            show_result(f"{display_name} Log", ok, output)
            if not ok:
                all_ok = False
                break

        if all_ok:
            st.success(f"{label} finished successfully.")
        else:
            st.error(f"{label} stopped because one step failed.")


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="title-box">
        <h1 style="margin:0;color:white;">🧠 Synthetic Data Major Project Dashboard</h1>
        <p style="margin:8px 0 0 0;color:#cbd5e1;">
            Tabular CTGAN + Image GAN + Odia synthetic text in one web application.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

module = st.selectbox(
    "Choose Module",
    ["Overview", "Tabular Data", "Image Data", "Odia Text"],
    key="main_module_select",
)


# =========================================================
# LOAD DATA
# =========================================================

# Original / full datasets
medical_processed_df = read_csv_safe("data/processed/binary_dataset.csv")
medical_synthetic_df = read_csv_safe("data/synthetic/synthetic_dataset.csv")
medical_ctgan_df = read_csv_safe("data/synthetic/ctgan_synthetic_dataset.csv")

# Small / demo datasets
medical_processed_small_df = read_csv_safe("data/processed/binary_dataset_small.csv")
medical_synthetic_small_df = read_csv_safe("data/synthetic/synthetic_dataset_small.csv")
medical_ctgan_small_df = read_csv_safe("data/synthetic/ctgan_synthetic_dataset_small.csv")

medical_results_df = read_csv_safe("outputs/reports/model_results.csv")
ctgan_loss_df = read_csv_safe("outputs/reports/ctgan_loss_values.csv")

image_results_df = read_csv_safe("outputs/reports/image_model_results.csv")
image_gan_loss_df = read_csv_safe("outputs/reports/image_gan_loss.csv")
image_raw_count = count_images("data/images/raw")
image_syn_count = count_images("data/images/synthetic")
raw_images = list_images("data/images/raw", limit=4)
syn_images = list_images("data/images/synthetic", limit=4)

odia_raw_df = read_csv_safe("data/text/raw/odia_text.csv")
odia_generated_df = read_csv_safe("data/text/synthetic/odia_generated_only.csv")
odia_aug_df = read_csv_safe("data/text/synthetic/odia_augmented_dataset.csv")
odia_diff_df = read_csv_safe("data/text/synthetic/odia_diffusion_inspired_augmented.csv")
odia_results_df = read_csv_safe("outputs/reports/odia_model_results.csv")


# =========================================================
# OVERVIEW
# =========================================================
if module == "Overview":
    current_processed = medical_processed_small_df if medical_processed_small_df is not None else medical_processed_df
    current_synthetic = medical_synthetic_small_df if medical_synthetic_small_df is not None else medical_synthetic_df
    current_ctgan = medical_ctgan_small_df if medical_ctgan_small_df is not None else medical_ctgan_df

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        metric_card("Medical Processed", len(current_processed) if current_processed is not None else 0)
    with a2:
        metric_card("Medical Synthetic", len(current_synthetic) if current_synthetic is not None else 0)
    with a3:
        metric_card("Medical CTGAN", len(current_ctgan) if current_ctgan is not None else 0)
    with a4:
        metric_card("Disease Classes", current_processed["prognosis"].nunique() if current_processed is not None else 0)

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        metric_card("Raw Images", image_raw_count)
    with b2:
        metric_card("Synthetic Images", image_syn_count)
    with b3:
        metric_card("Odia Raw", len(odia_raw_df) if odia_raw_df is not None else 0)
    with b4:
        metric_card("Odia Final", len(odia_aug_df) if odia_aug_df is not None else 0)

    summary_df = pd.DataFrame([
        {
            "Module": "Medical Tabular",
            "Raw/Processed": len(current_processed) if current_processed is not None else 0,
            "Synthetic": len(current_synthetic) if current_synthetic is not None else 0,
            "CTGAN": len(current_ctgan) if current_ctgan is not None else 0,
        },
        {
            "Module": "Medical Images",
            "Raw/Processed": image_raw_count,
            "Synthetic": image_syn_count,
            "CTGAN": image_syn_count,
        },
        {
            "Module": "Odia Text",
            "Raw/Processed": len(odia_raw_df) if odia_raw_df is not None else 0,
            "Synthetic": len(odia_aug_df) if odia_aug_df is not None else 0,
            "CTGAN": len(odia_diff_df) if odia_diff_df is not None else 0,
        },
    ])

    st.markdown("### Raw vs Synthetic Summary")
    st.dataframe(summary_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Raw / Processed Counts")
        st.bar_chart(summary_df.set_index("Module")["Raw/Processed"])
    with c2:
        st.markdown("#### Synthetic Counts")
        st.bar_chart(summary_df.set_index("Module")["Synthetic"])


# =========================================================
# TABULAR DATA
# =========================================================
elif module == "Tabular Data":
    st.subheader("Medical Tabular Data")

    current_processed = medical_processed_small_df if medical_processed_small_df is not None else medical_processed_df
    current_synthetic = medical_synthetic_small_df if medical_synthetic_small_df is not None else medical_synthetic_df
    current_ctgan = medical_ctgan_small_df if medical_ctgan_small_df is not None else medical_ctgan_df

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Processed Rows", len(current_processed) if current_processed is not None else 0)
    with c2:
        metric_card("Baseline Synthetic", len(current_synthetic) if current_synthetic is not None else 0)
    with c3:
        metric_card("CTGAN Synthetic", len(current_ctgan) if current_ctgan is not None else 0)

    st.markdown("### Run Tabular Pipeline")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        action_button("Run Preprocessing", "src/data/preprocess_data.py", "tab_pre")
    with r2:
        action_button("Build Features", "src/data/build_features.py", "tab_feat")
    with r3:
        action_button("Reduce to Small Dataset", "src/data/reduce_tabular_data.py", "tab_reduce")
    with r4:
        action_button("Generate Baseline Synthetic", "src/synth/generate_synthetic.py", "tab_syn")

    r5, r6, r7 = st.columns(3)
    with r5:
        action_button("Train CTGAN", "src/synth/generate_ctgan_tabular.py", "tab_ctgan")
    with r6:
        action_button("Train Tabular Model", "src/train/train_model.py", "tab_train")
    with r7:
        action_button("Run One-Disease Demo", "src/synth/demo_generate_one.py", "tab_demo")

    combined_action(
        "Run Full Tabular Demo",
        [
            ("Preprocessing", "src/data/preprocess_data.py"),
            ("Build Features", "src/data/build_features.py"),
            ("Reduce Tabular Data", "src/data/reduce_tabular_data.py"),
            ("Generate Baseline Synthetic", "src/synth/generate_synthetic.py"),
            ("Train CTGAN", "src/synth/generate_ctgan_tabular.py"),
            ("Train Tabular Model", "src/train/train_model.py"),
        ],
        "tab_full_demo",
    )

    if medical_results_df is not None:
        st.markdown("### Tabular Model Results")
        st.dataframe(medical_results_df, use_container_width=True)

    if current_processed is not None:
        st.markdown("### Disease Distribution - Processed")
        st.bar_chart(current_processed["prognosis"].value_counts())

    if current_synthetic is not None:
        st.markdown("### Disease Distribution - Synthetic")
        st.bar_chart(current_synthetic["prognosis"].value_counts())

    if ctgan_loss_df is not None:
        st.markdown("### CTGAN Loss Graph")
        ctgan_loss_df.columns = [c.strip() for c in ctgan_loss_df.columns]
        if all(col in ctgan_loss_df.columns for col in ["Epoch", "Generator Loss", "Discriminator Loss"]):
            st.line_chart(ctgan_loss_df.set_index("Epoch")[["Generator Loss", "Discriminator Loss"]])
        else:
            st.dataframe(ctgan_loss_df, use_container_width=True)

    s1, s2 = st.columns(2)
    with s1:
        if current_processed is not None:
            st.markdown("### Processed Sample")
            st.dataframe(current_processed.head(), use_container_width=True)
    with s2:
        if current_ctgan is not None:
            st.markdown("### CTGAN Sample")
            st.dataframe(current_ctgan.head(), use_container_width=True)


# =========================================================
# IMAGE DATA
# =========================================================
elif module == "Image Data":
    st.subheader("Medical Image Data")

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Raw Images", image_raw_count)
    with c2:
        metric_card("Synthetic Images", image_syn_count)
    with c3:
        metric_card("Images Added", max(image_syn_count - image_raw_count, 0))

    st.markdown("### Run Image Pipeline")
    r1, r2, r3 = st.columns(3)
    with r1:
        action_button("Run Image Augmentation", "src/image/augment_images.py", "img_aug")
    with r2:
        action_button("Train Image GAN", "src/image/train_image_gan.py", "img_gan")
    with r3:
        action_button("Train Image Classifier", "src/image/train_image_model.py", "img_cls")

    combined_action(
        "Run Full Image Demo",
        [
            ("Image Augmentation", "src/image/augment_images.py"),
            ("Image GAN Training", "src/image/train_image_gan.py"),
            ("Image Classifier Training", "src/image/train_image_model.py"),
        ],
        "img_full_demo",
    )

    i1, i2 = st.columns(2)
    with i1:
        st.markdown("### Raw Image Samples")
        if raw_images:
            for img in raw_images:
                st.image(str(img), caption=img.name, use_container_width=True)
        else:
            st.info("No raw images found.")

    with i2:
        st.markdown("### Synthetic Image Samples")
        if syn_images:
            for img in syn_images:
                st.image(str(img), caption=img.name, use_container_width=True)
        else:
            st.info("No synthetic images found.")

    if image_gan_loss_df is not None:
        st.markdown("### Image GAN Loss Graph")
        image_gan_loss_df.columns = [c.strip() for c in image_gan_loss_df.columns]
        if all(col in image_gan_loss_df.columns for col in ["Epoch", "Discriminator Loss", "Generator Loss"]):
            st.line_chart(image_gan_loss_df.set_index("Epoch")[["Generator Loss", "Discriminator Loss"]])
        else:
            st.dataframe(image_gan_loss_df, use_container_width=True)

    if image_results_df is not None:
        st.markdown("### Image Model Results")
        st.dataframe(image_results_df, use_container_width=True)


# =========================================================
# ODIA TEXT
# =========================================================
elif module == "Odia Text":
    st.subheader("Odia Low-Resource Text")

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Raw Rows", len(odia_raw_df) if odia_raw_df is not None else 0)
    with c2:
        metric_card("Generated Rows", len(odia_generated_df) if odia_generated_df is not None else 0)
    with c3:
        metric_card("Final Rows", len(odia_aug_df) if odia_aug_df is not None else 0)

    st.markdown("### Run Text Pipeline")
    r1, r2, r3 = st.columns(3)
    with r1:
        action_button("Generate Synthetic Odia Text", "src/text/generate_synthetic_text.py", "txt_syn")
    with r2:
        action_button("Run Diffusion-Inspired Text", "src/text/diffusion_inspired_text.py", "txt_diff")
    with r3:
        action_button("Train Odia Text Model", "src/text/train_odia_model.py", "txt_train")

    combined_action(
        "Generate More Text + Train Model",
        [
            ("Generate Synthetic Odia Text", "src/text/generate_synthetic_text.py"),
            ("Run Diffusion-Inspired Text", "src/text/diffusion_inspired_text.py"),
            ("Train Odia Text Model", "src/text/train_odia_model.py"),
        ],
        "txt_full_demo",
    )

    t1, t2 = st.columns(2)
    with t1:
        if odia_raw_df is not None:
            st.markdown("### Raw Odia Text")
            st.dataframe(odia_raw_df.head(10), use_container_width=True)
            st.markdown("#### Raw Label Distribution")
            st.bar_chart(odia_raw_df["label"].value_counts())

    with t2:
        if odia_diff_df is not None:
            st.markdown("### Diffusion-Inspired Odia Text")
            st.dataframe(odia_diff_df.head(10), use_container_width=True)
            st.markdown("#### Synthetic Label Distribution")
            st.bar_chart(odia_diff_df["label"].value_counts())
        elif odia_aug_df is not None:
            st.markdown("### Augmented Odia Text")
            st.dataframe(odia_aug_df.head(10), use_container_width=True)
            st.markdown("#### Synthetic Label Distribution")
            st.bar_chart(odia_aug_df["label"].value_counts())

    if odia_results_df is not None:
        st.markdown("### Odia Model Results")
        st.dataframe(odia_results_df, use_container_width=True)