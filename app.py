
import streamlit as st
import ollama
import pandas as pd
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="LLM Sampling Analyzer",
    page_icon="🔬",
    layout="wide"
)

# --------------------------------
# LOCAL OLLAMA MODELS
# --------------------------------

LOCAL_MODELS = {
    "Llama 3.2 (1B)": "llama3.2:1b",
    "Qwen 2.5 (0.5B)": "qwen2.5:0.5b"
}

# --------------------------------
# APP TITLE
# --------------------------------

st.title("🔬 LLM Decoding Parameter & Sampling Analysis")

st.markdown("""
This application investigates how **Temperature, Top-K, and Top-P**
affect the consistency and diversity of Large Language Model outputs.

Experiments are performed locally using Ollama with Llama 3.2 and Qwen 2.5.
""")

st.divider()

# --------------------------------
# SIDEBAR CONTROLS
# --------------------------------

st.sidebar.header("⚙️ Experiment Controls")

model_choice = st.sidebar.selectbox(
    "Select Model",
    list(LOCAL_MODELS.keys())
)

model_name = LOCAL_MODELS[model_choice]

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.5,
    value=0.7,
    step=0.1
)

top_k = st.sidebar.slider(
    "Top-K",
    min_value=1,
    max_value=100,
    value=40,
    step=1
)

top_p = st.sidebar.slider(
    "Top-P",
    min_value=0.1,
    max_value=1.0,
    value=0.9,
    step=0.05
)

runs = st.sidebar.number_input(
    "Generation Runs",
    min_value=1,
    max_value=5,
    value=3,
    step=1
)

st.sidebar.divider()

st.sidebar.caption(
    f"Running locally with Ollama: {model_name}"
)

# --------------------------------
# MODEL CONNECTION CHECK
# --------------------------------

with st.expander("Model Connection Status"):

    try:
        available_models = ollama.list()

        installed_models = [
            model.model for model in available_models.models
        ]

        st.write("Installed Models:")

        for installed_model in installed_models:
            st.write(f"✅ {installed_model}")

        if model_name in installed_models:
            st.success(f"Connected! Selected model: {model_name}")
        else:
            st.warning(
                f"{model_name} was not found in Ollama. "
                "Please check your installed models."
            )

    except Exception as e:
        st.error(f"Could not connect to Ollama: {e}")

# --------------------------------
# USER PROMPT
# --------------------------------

st.subheader("📝 Experiment Prompt")

user_prompt = st.text_area(
    "Enter your test prompt:",
    value="What is the capital of France?",
    height=120
)

# --------------------------------
# RUN LIVE EXPERIMENT
# --------------------------------

if st.button("🚀 Run Live Experiment", type="primary"):

    if not user_prompt.strip():

        st.warning("Please enter a prompt before running the experiment.")

    else:

        outputs = []

        st.subheader("📌 Generated Responses")

        try:

            with st.spinner(
                f"Generating responses using {model_choice}..."
            ):

                for run_number in range(1, int(runs) + 1):

                    response = ollama.generate(
                        model=model_name,
                        prompt=user_prompt,
                        options={
                            "temperature": temperature,
                            "top_k": top_k,
                            "top_p": top_p
                        }
                    )

                    outputs.append(response["response"].strip())

            st.success("Experiment completed successfully!")

            # Display individual responses

            for index, output in enumerate(outputs):

                with st.expander(f"Run {index + 1}", expanded=True):

                    st.write(output)

            # --------------------------------
            # EXPERIMENT CONFIGURATION SUMMARY
            # --------------------------------

            st.divider()

            st.subheader("📊 Experiment Configuration")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Selected Model", model_choice)
            col2.metric("Temperature", temperature)
            col3.metric("Top-K", top_k)
            col4.metric("Top-P", top_p)

            st.caption(f"Total generation runs: {runs}")

        except ConnectionError:

            st.error(
                "Cannot connect to Ollama. "
                "Please make sure the Ollama application is running."
            )

        except ollama.ResponseError as e:

            st.error(f"Ollama model error: {e}")

        except Exception as e:

            st.error(f"An unexpected error occurred: {e}")

# --------------------------------
# BENCHMARK RESULTS DATASET
# --------------------------------

st.divider()

st.subheader("📊 Benchmark Results Dataset")

if os.path.exists("experiment_results.csv"):

    try:

        df = pd.read_csv("experiment_results.csv")

        st.dataframe(
            df,
            use_container_width=True
        )

        st.caption(f"Total benchmark records: {len(df)}")

        # Download CSV

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Benchmark Results",
            data=csv_data,
            file_name="experiment_results.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"Could not read benchmark dataset: {e}")

else:

    st.info(
        "No benchmark dataset found yet. "
        "Run runner.py to generate experiment_results.csv."
    )

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "LLM Decoding Parameter & Sampling Analysis | "
    "Local Experiments using Llama 3.2 and Qwen 2.5 via Ollama"
)
