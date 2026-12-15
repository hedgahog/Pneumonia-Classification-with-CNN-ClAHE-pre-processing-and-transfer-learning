{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "markdown",
      "source": [
        "### 0. Load external dataset"
      ],
      "metadata": {
        "id": "cvfOef7muKBX"
      }
    },
    {
      "cell_type": "code",
      "execution_count": 1,
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "55PumP4lT0su",
        "outputId": "49411db5-ad85-4d0f-9af0-efb46330790f"
      },
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Downloading to /root/.cache/kagglehub/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset/1.archive...\n"
          ]
        },
        {
          "output_type": "stream",
          "name": "stderr",
          "text": [
            "100%|██████████| 1.66G/1.66G [00:28<00:00, 61.7MB/s]"
          ]
        },
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Extracting files...\n"
          ]
        },
        {
          "output_type": "stream",
          "name": "stderr",
          "text": [
            "\n"
          ]
        },
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Path to dataset files: /root/.cache/kagglehub/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset/versions/1\n"
          ]
        }
      ],
      "source": [
        "import kagglehub\n",
        "\n",
        "# Download latest version\n",
        "path = kagglehub.dataset_download(\"yusufmurtaza01/chest-xray-pneumonia-balanced-dataset\")\n",
        "\n",
        "print(\"Path to dataset files:\", path)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "0155b9e3"
      },
      "source": [
        "### 1. Mount Google Drive"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "d61c6959",
        "outputId": "43c90694-45a5-4250-cd4a-ccb0210f1640"
      },
      "source": [
        "from google.colab import drive\n",
        "drive.mount('/content/drive')"
      ],
      "execution_count": 2,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Mounted at /content/drive\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "0074923c"
      },
      "source": [
        "### 2. Define Dataset Loader and Load Models\n",
        "We will inspect the downloaded Kaggle dataset directory, set up a test data generator (with standard normalization/resizing matching your models, typically 224x224 or 150x150), and load the four saved models from `/content/drive/MyDrive/CS271_Project/saved_models`."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "6fd5ee3a",
        "outputId": "4bd49665-4482-4d70-b83b-6709175b42ef"
      },
      "source": [
        "import os\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "import tensorflow as tf\n",
        "from tensorflow.keras.preprocessing.image import ImageDataGenerator\n",
        "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix\n",
        "\n",
        "# Identify the test directory in the downloaded dataset\n",
        "# Kaggle chest-xray datasets typically have 'test' or 'val' subfolders\n",
        "print(\"Dataset path:\", path)\n",
        "for root, dirs, files in os.walk(path):\n",
        "    if 'test' in dirs:\n",
        "        test_dir = os.path.join(root, 'test')\n",
        "        print(\"Found test directory:\", test_dir)\n",
        "        break\n",
        "else:\n",
        "    # Fallback to the main path if no distinct 'test' folder exists\n",
        "    test_dir = path\n",
        "    print(\"Using base path as test directory:\", test_dir)\n",
        "\n",
        "# Define image parameters (adjust target_size if your models expect a different resolution, e.g., (150, 150))\n",
        "IMG_SIZE = (224, 224)\n",
        "BATCH_SIZE = 32\n",
        "\n",
        "test_datagen = ImageDataGenerator(rescale=1./255)\n",
        "\n",
        "test_generator = test_datagen.flow_from_directory(\n",
        "    test_dir,\n",
        "    target_size=IMG_SIZE,\n",
        "    batch_size=BATCH_SIZE,\n",
        "    class_mode='binary',  # or 'categorical' depending on your model outputs\n",
        "    shuffle=False\n",
        ")\n",
        "\n",
        "# Retrieve true labels and filenames\n",
        "y_true = test_generator.classes\n",
        "class_labels = list(test_generator.class_indices.keys())\n",
        "print(\"Classes found:\", class_labels)"
      ],
      "execution_count": 3,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Dataset path: /root/.cache/kagglehub/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset/versions/1\n",
            "Found test directory: /root/.cache/kagglehub/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset/versions/1/test\n",
            "Found 30 images belonging to 2 classes.\n",
            "Classes found: ['NORMAL', 'PNEUMONIA']\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "287d0ea8",
        "outputId": "307904fe-6c67-4b82-9b19-0902e270db1f"
      },
      "source": [
        "# Let's check the structure of the dataset to find where the ~8000 images are stored\n",
        "for item in os.listdir(path):\n",
        "    item_path = os.path.join(path, item)\n",
        "    if os.path.isdir(item_path):\n",
        "        # Count images inside subdirectories\n",
        "        num_images = sum([len(files) for r, d, files in os.walk(item_path)])\n",
        "        print(f\"Directory: {item} contains {num_images} images\")"
      ],
      "execution_count": 4,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Directory: test contains 30 images\n",
            "Directory: val contains 1700 images\n",
            "Directory: train contains 6800 images\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "7c466d90"
      },
      "source": [
        "We set `evaluation_dir` to point to `'train'` first as an option, but in this run, we will use the validation set as it hase less images."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "85f208e3",
        "outputId": "b125e36d-7057-4428-a6c8-0992fc153b07"
      },
      "source": [
        "# We will set our evaluation directory to the folder containing the bulk of the dataset (e.g., 'train' folder or the full root)\n",
        "train_dir = os.path.join(path, 'train')\n",
        "if os.path.exists(train_dir):\n",
        "    evaluation_dir = train_dir\n",
        "    print(f\"Setting evaluation directory to: {evaluation_dir}\")\n",
        "else:\n",
        "    evaluation_dir = path\n",
        "    print(f\"Using root directory for evaluation: {evaluation_dir}\")"
      ],
      "execution_count": null,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Setting evaluation directory to: /root/.cache/kagglehub/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset/versions/1/train\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "33dafa2e"
      },
      "source": [
        "Let's update the evaluation code to run predictions on this complete folder."
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "# Locate and load the 4 models\n",
        "models_dir = \"/content/drive/MyDrive/CS271_Project/saved_models\"\n",
        "model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5') or f.endswith('.keras') or os.path.isdir(os.path.join(models_dir, f))]\n",
        "\n",
        "print(\"Found models in directory:\", model_files)\n",
        "\n",
        "loaded_models = {}\n",
        "# We will attempt to load up to 4 models found in that directory\n",
        "for model_name in sorted(model_files)[:4]:\n",
        "    model_path = os.path.join(models_dir, model_name)\n",
        "    try:\n",
        "        print(f\"Loading {model_name}...\")\n",
        "        loaded_models[model_name] = tf.keras.models.load_model(model_path)\n",
        "        print(f\"Successfully loaded {model_name}\")\n",
        "    except Exception as e:\n",
        "        print(f\"Error loading {model_name}: {e}\")"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "4QTwbNcTZQ3o",
        "outputId": "3a780e29-daaa-4426-e7e8-9ca8c7570d57"
      },
      "execution_count": 5,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Found models in directory: ['vanilla_best.keras', 'intermediate_best.keras', 'densenet121_best.keras', 'resnet50_best.keras']\n",
            "Loading densenet121_best.keras...\n",
            "Successfully loaded densenet121_best.keras\n",
            "Loading intermediate_best.keras...\n",
            "Successfully loaded intermediate_best.keras\n",
            "Loading resnet50_best.keras...\n",
            "Successfully loaded resnet50_best.keras\n",
            "Loading vanilla_best.keras...\n",
            "Successfully loaded vanilla_best.keras\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "source": [
        "# Will use the val folder which contains 1,700 images"
      ],
      "metadata": {
        "id": "dB8zXMOVuwHB"
      }
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "5ae9db1c"
      },
      "source": [
        "### 3. Evaluate Models and Collect Metrics"
      ]
    },
    {
      "cell_type": "markdown",
      "source": [
        "Vanilla and intermediate models are using the 0 label for Pneumonia, and 1 for normal, while the resnet and densenet models have the labels flipped. We will evaluate them in two separate groups so the label misorientation is not an issue."
      ],
      "metadata": {
        "id": "PBTPVfoEtrH8"
      }
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 453
        },
        "id": "9ca99f0f",
        "outputId": "f83b4c16-6025-4ec1-ea76-05021e8c7459"
      },
      "source": [
        "# Re-evaluating models in separate groups with correct label orientations\n",
        "results_corrected = []\n",
        "\n",
        "# Group 1: Standard Directory-mapped Models (NORMAL=0, PNEUMONIA=1)\n",
        "standard_models = ['densenet121_best.keras', 'resnet50_best.keras']\n",
        "\n",
        "# Group 2: Manual Loader-mapped Models (PNEUMONIA=0, NORMAL=1)\n",
        "custom_models = ['vanilla_best.keras', 'intermediate_best.keras']\n",
        "\n",
        "for name, model in loaded_models.items():\n",
        "    print(f\"\\nEvaluating {name}...\")\n",
        "\n",
        "    # Automatically detect size and color channels\n",
        "    input_shape = model.input_shape\n",
        "    height, width = input_shape[1], input_shape[2]\n",
        "    channels = input_shape[3] if len(input_shape) > 3 else 3\n",
        "    color_mode = 'grayscale' if channels == 1 else 'rgb'\n",
        "\n",
        "    # Generate evaluation data\n",
        "    model_test_generator = test_datagen.flow_from_directory(\n",
        "        fast_evaluation_dir,\n",
        "        target_size=(height, width),\n",
        "        color_mode=color_mode,\n",
        "        batch_size=BATCH_SIZE,\n",
        "        class_mode='binary',\n",
        "        shuffle=False\n",
        "    )\n",
        "\n",
        "    model_test_generator.reset()\n",
        "\n",
        "    # Standard Keras directory classes: 0 = NORMAL, 1 = PNEUMONIA\n",
        "    y_true_dir = model_test_generator.classes\n",
        "\n",
        "    # Predict probabilities\n",
        "    y_pred_prob = model.predict(model_test_generator, verbose=1)\n",
        "    if y_pred_prob.shape[1] == 1:\n",
        "        y_pred = (y_pred_prob > 0.5).astype(int).flatten()\n",
        "        y_pred_prob_pos = y_pred_prob.flatten()\n",
        "    else:\n",
        "        y_pred = np.argmax(y_pred_prob, axis=1)\n",
        "        y_pred_prob_pos = y_pred_prob[:, 1]\n",
        "\n",
        "    # Determine correct ground truth mapping based on training configuration\n",
        "    if name in custom_models:\n",
        "        # Standard Normal (0) becomes (1). Standard Pneumonia (1) becomes (0).\n",
        "        y_true_final = 1 - y_true_dir\n",
        "    else:\n",
        "        y_true_final = y_true_dir\n",
        "\n",
        "    # Calculate metrics using correct class references\n",
        "    acc = accuracy_score(y_true_final, y_pred)\n",
        "    prec = precision_score(y_true_final, y_pred, average='binary', zero_division=0)\n",
        "    rec = recall_score(y_true_final, y_pred, average='binary', zero_division=0)\n",
        "    f1 = f1_score(y_true_final, y_pred, average='binary', zero_division=0)\n",
        "    try:\n",
        "        # Keep y_pred_prob_pos as is; pairing it with the mapped y_true_final calculates the correct alignment\n",
        "        auc = roc_auc_score(y_true_final, y_pred_prob_pos)\n",
        "    except Exception as e:\n",
        "        auc = np.nan\n",
        "\n",
        "    results_corrected.append({\n",
        "        'Model': name,\n",
        "        'Accuracy': acc,\n",
        "        'Precision': prec,\n",
        "        'Recall': rec,\n",
        "        'F1-Score': f1,\n",
        "        'AUC': auc\n",
        "    })\n",
        "\n",
        "df_results_corrected = pd.DataFrame(results_corrected)\n",
        "\n",
        "# Style and display comparative table\n",
        "df_styled_corrected = df_results_corrected.copy()\n",
        "for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:\n",
        "    df_styled_corrected[col] = df_styled_corrected[col].map(lambda x: f\"{x * 100:.2f}%\")\n",
        "df_styled_corrected['AUC'] = df_styled_corrected['AUC'].map(lambda x: f\"{x:.4f}\")\n",
        "\n",
        "display(df_styled_corrected)"
      ],
      "execution_count": null,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "\n",
            "Evaluating densenet121_best.keras...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m386s\u001b[0m 7s/step\n",
            "\n",
            "Evaluating intermediate_best.keras...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m46s\u001b[0m 848ms/step\n",
            "\n",
            "Evaluating resnet50_best.keras...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m333s\u001b[0m 6s/step\n",
            "\n",
            "Evaluating vanilla_best.keras...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m48s\u001b[0m 873ms/step\n"
          ]
        },
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "                     Model Accuracy Precision   Recall F1-Score     AUC\n",
              "0   densenet121_best.keras   90.71%    87.94%   94.35%   91.03%  0.9714\n",
              "1  intermediate_best.keras   56.41%   100.00%   12.82%   22.73%  0.9716\n",
              "2      resnet50_best.keras   51.18%    50.60%  100.00%   67.19%  0.9666\n",
              "3       vanilla_best.keras   94.94%    95.37%   94.47%   94.92%  0.9878"
            ],
            "text/html": [
              "\n",
              "  <div id=\"df-fb61118d-4e2b-4f65-af7b-db9b1b48892e\" class=\"colab-df-container\">\n",
              "    <div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>Model</th>\n",
              "      <th>Accuracy</th>\n",
              "      <th>Precision</th>\n",
              "      <th>Recall</th>\n",
              "      <th>F1-Score</th>\n",
              "      <th>AUC</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>0</th>\n",
              "      <td>densenet121_best.keras</td>\n",
              "      <td>90.71%</td>\n",
              "      <td>87.94%</td>\n",
              "      <td>94.35%</td>\n",
              "      <td>91.03%</td>\n",
              "      <td>0.9714</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>1</th>\n",
              "      <td>intermediate_best.keras</td>\n",
              "      <td>56.41%</td>\n",
              "      <td>100.00%</td>\n",
              "      <td>12.82%</td>\n",
              "      <td>22.73%</td>\n",
              "      <td>0.9716</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>2</th>\n",
              "      <td>resnet50_best.keras</td>\n",
              "      <td>51.18%</td>\n",
              "      <td>50.60%</td>\n",
              "      <td>100.00%</td>\n",
              "      <td>67.19%</td>\n",
              "      <td>0.9666</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>3</th>\n",
              "      <td>vanilla_best.keras</td>\n",
              "      <td>94.94%</td>\n",
              "      <td>95.37%</td>\n",
              "      <td>94.47%</td>\n",
              "      <td>94.92%</td>\n",
              "      <td>0.9878</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>\n",
              "    <div class=\"colab-df-buttons\">\n",
              "\n",
              "  <div class=\"colab-df-container\">\n",
              "    <button class=\"colab-df-convert\" onclick=\"convertToInteractive('df-fb61118d-4e2b-4f65-af7b-db9b1b48892e')\"\n",
              "            title=\"Convert this dataframe to an interactive table.\"\n",
              "            style=\"display:none;\">\n",
              "\n",
              "  <svg xmlns=\"http://www.w3.org/2000/svg\" height=\"24px\" viewBox=\"0 -960 960 960\">\n",
              "    <path d=\"M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z\"/>\n",
              "  </svg>\n",
              "    </button>\n",
              "\n",
              "  <style>\n",
              "    .colab-df-container {\n",
              "      display:flex;\n",
              "      gap: 12px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert {\n",
              "      background-color: #E8F0FE;\n",
              "      border: none;\n",
              "      border-radius: 50%;\n",
              "      cursor: pointer;\n",
              "      display: none;\n",
              "      fill: #1967D2;\n",
              "      height: 32px;\n",
              "      padding: 0 0 0 0;\n",
              "      width: 32px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert:hover {\n",
              "      background-color: #E2EBFA;\n",
              "      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);\n",
              "      fill: #174EA6;\n",
              "    }\n",
              "\n",
              "    .colab-df-buttons div {\n",
              "      margin-bottom: 4px;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert {\n",
              "      background-color: #3B4455;\n",
              "      fill: #D2E3FC;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert:hover {\n",
              "      background-color: #434B5C;\n",
              "      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);\n",
              "      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));\n",
              "      fill: #FFFFFF;\n",
              "    }\n",
              "  </style>\n",
              "\n",
              "    <script>\n",
              "      const buttonEl =\n",
              "        document.querySelector('#df-fb61118d-4e2b-4f65-af7b-db9b1b48892e button.colab-df-convert');\n",
              "      buttonEl.style.display =\n",
              "        google.colab.kernel.accessAllowed ? 'block' : 'none';\n",
              "\n",
              "      async function convertToInteractive(key) {\n",
              "        const element = document.querySelector('#df-fb61118d-4e2b-4f65-af7b-db9b1b48892e');\n",
              "        const dataTable =\n",
              "          await google.colab.kernel.invokeFunction('convertToInteractive',\n",
              "                                                    [key], {});\n",
              "        if (!dataTable) return;\n",
              "\n",
              "        const docLinkHtml = 'Like what you see? Visit the ' +\n",
              "          '<a target=\"_blank\" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'\n",
              "          + ' to learn more about interactive tables.';\n",
              "        element.innerHTML = '';\n",
              "        dataTable['output_type'] = 'display_data';\n",
              "        await google.colab.output.renderOutput(dataTable, element);\n",
              "        const docLink = document.createElement('div');\n",
              "        docLink.innerHTML = docLinkHtml;\n",
              "        element.appendChild(docLink);\n",
              "      }\n",
              "    </script>\n",
              "  </div>\n",
              "\n",
              "\n",
              "  <div id=\"id_749f861d-ab3b-49b3-b376-224a296043d8\">\n",
              "    <style>\n",
              "      .colab-df-generate {\n",
              "        background-color: #E8F0FE;\n",
              "        border: none;\n",
              "        border-radius: 50%;\n",
              "        cursor: pointer;\n",
              "        display: none;\n",
              "        fill: #1967D2;\n",
              "        height: 32px;\n",
              "        padding: 0 0 0 0;\n",
              "        width: 32px;\n",
              "      }\n",
              "\n",
              "      .colab-df-generate:hover {\n",
              "        background-color: #E2EBFA;\n",
              "        box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);\n",
              "        fill: #174EA6;\n",
              "      }\n",
              "\n",
              "      [theme=dark] .colab-df-generate {\n",
              "        background-color: #3B4455;\n",
              "        fill: #D2E3FC;\n",
              "      }\n",
              "\n",
              "      [theme=dark] .colab-df-generate:hover {\n",
              "        background-color: #434B5C;\n",
              "        box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);\n",
              "        filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));\n",
              "        fill: #FFFFFF;\n",
              "      }\n",
              "    </style>\n",
              "    <button class=\"colab-df-generate\" onclick=\"generateWithVariable('df_styled_corrected')\"\n",
              "            title=\"Generate code using this dataframe.\"\n",
              "            style=\"display:none;\">\n",
              "\n",
              "  <svg xmlns=\"http://www.w3.org/2000/svg\" height=\"24px\"viewBox=\"0 0 24 24\"\n",
              "       width=\"24px\">\n",
              "    <path d=\"M7,19H8.4L18.45,9,17,7.55,7,17.6ZM5,21V16.75L18.45,3.32a2,2,0,0,1,2.83,0l1.4,1.43a1.91,1.91,0,0,1,.58,1.4,1.91,1.91,0,0,1-.58,1.4L9.25,21ZM18.45,9,17,7.55Zm-12,3A5.31,5.31,0,0,0,4.9,8.1,5.31,5.31,0,0,0,1,6.5,5.31,5.31,0,0,0,4.9,4.9,5.31,5.31,0,0,0,6.5,1,5.31,5.31,0,0,0,8.1,4.9,5.31,5.31,0,0,0,12,6.5,5.46,5.46,0,0,0,6.5,12Z\"/>\n",
              "  </svg>\n",
              "    </button>\n",
              "    <script>\n",
              "      (() => {\n",
              "      const buttonEl =\n",
              "        document.querySelector('#id_749f861d-ab3b-49b3-b376-224a296043d8 button.colab-df-generate');\n",
              "      buttonEl.style.display =\n",
              "        google.colab.kernel.accessAllowed ? 'block' : 'none';\n",
              "\n",
              "      buttonEl.onclick = () => {\n",
              "        google.colab.notebook.generateWithVariable('df_styled_corrected');\n",
              "      }\n",
              "      })();\n",
              "    </script>\n",
              "  </div>\n",
              "\n",
              "    </div>\n",
              "  </div>\n"
            ],
            "application/vnd.google.colaboratory.intrinsic+json": {
              "type": "dataframe",
              "variable_name": "df_styled_corrected",
              "summary": "{\n  \"name\": \"df_styled_corrected\",\n  \"rows\": 4,\n  \"fields\": [\n    {\n      \"column\": \"Model\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 4,\n        \"samples\": [\n          \"intermediate_best.keras\",\n          \"vanilla_best.keras\",\n          \"densenet121_best.keras\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Accuracy\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 4,\n        \"samples\": [\n          \"56.41%\",\n          \"94.94%\",\n          \"90.71%\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Precision\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 4,\n        \"samples\": [\n          \"100.00%\",\n          \"95.37%\",\n          \"87.94%\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Recall\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 4,\n        \"samples\": [\n          \"12.82%\",\n          \"94.47%\",\n          \"94.35%\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"F1-Score\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 4,\n        \"samples\": [\n          \"22.73%\",\n          \"94.92%\",\n          \"91.03%\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"AUC\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 4,\n        \"samples\": [\n          \"0.9716\",\n          \"0.9878\",\n          \"0.9714\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    }\n  ]\n}"
            }
          },
          "metadata": {}
        }
      ]
    },
    {
      "cell_type": "markdown",
      "source": [
        "### 4. Plot Model Comparisons Side-by-Side"
      ],
      "metadata": {
        "id": "u0zp1v31tfmQ"
      }
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 368
        },
        "id": "2114c628",
        "outputId": "c3ae2fe3-4e29-4740-99b9-c93dd4c3ccc4"
      },
      "source": [
        "# Reorder models: densenet, resnet, intermediate, vanilla\n",
        "order_map = {\n",
        "    'densenet121_best.keras': 0,\n",
        "    'resnet50_best.keras': 1,\n",
        "    'intermediate_best.keras': 2,\n",
        "    'vanilla_best.keras': 3\n",
        "}\n",
        "\n",
        "df_sorted = df_results_corrected.copy()\n",
        "df_sorted['order'] = df_sorted['Model'].map(order_map)\n",
        "df_sorted = df_sorted.sort_values('order').drop(columns=['order'])\n",
        "\n",
        "# Plot comparison with corrected label orientations side-by-side using ordered models\n",
        "df_melted_corrected = df_sorted.melt(id_vars='Model', var_name='Metric', value_name='Value')\n",
        "\n",
        "plt.figure(figsize=(14, 7))\n",
        "sns.barplot(x='Metric', y='Value', hue='Model', data=df_melted_corrected, palette='viridis')\n",
        "plt.title('Corrected Comparison of CNN Models (Ordered) on External Dataset', fontsize=16)\n",
        "plt.xlabel('Metrics', fontsize=12)\n",
        "plt.ylabel('Score', fontsize=12)\n",
        "plt.ylim(0, 1.05)\n",
        "plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')\n",
        "plt.grid(axis='y', linestyle='--', alpha=0.7)\n",
        "plt.tight_layout()\n",
        "plt.show()"
      ],
      "execution_count": null,
      "outputs": [
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "<Figure size 1400x700 with 1 Axes>"
            ],
            "image/png": "iVBORw0KGgoAAAANSUhEUgAABWsAAAKyCAYAAACjRoyAAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjEwLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlHJYcgAAAAlwSFlzAAAPYQAAD2EBqD+naQAAxA9JREFUeJzs3Xd4FNUax/HfpickIZQktEBooSglVBGRTgAJvaMUsaAg3YKXKgqKUu2Vpl4Lgg1FBAlSFAjSpAuBSJMOQgJp5/7B3SFLNiRBIIt8P8/Do3mnnTMzZ2b23bNnbMYYIwAAAAAAAABArnLL7QIAAAAAAAAAAEjWAgAAAAAAAIBLIFkLAAAAAAAAAC6AZC0AAAAAAAAAuACStQAAAAAAAADgAkjWAgAAAAAAAIALIFkLAAAAAAAAAC6AZC0AAAAAAAAAuACStQAAAAAAAADgAkjWAtfgxx9/VJ8+fRQREaHAwEB5e3urcOHCatq0qaZOnapjx47ldhFvK+Hh4bLZbNq3b981Lb99+3YNHTpUkZGRKlCggDw9PVWgQAHVqVNHI0aM0Pbt269vgW8D//SY/JscPHhQDzzwgIoUKSIPDw/ZbDb17t07R+v4888/NXLkSN11110KDg6Wp6engoKCVK1aNQ0aNEjr1q3LsIzNZrP+OZtuV6ZMGdlsNsXExDjEx44day3fqlWrTJf/8MMPZbPZ1KBBgxzVyX6O2Gw2DRo06Krzvvzyy9a8Hh4eOdrOtdq3b59sNpvCw8Ovy/pmzZp1Tcf+WrVr106+vr46cOBApvMsWrRIPXr0UMmSJeXn56fAwEBVrFhRAwYM0NatW29o+W72/rhRYmJinJ7/K1eulM1m01NPPZU7BbuO0l8LrvYvp9eA2921toEr97ubm5vy5s2rEiVKKCoqSiNHjtS2bdtuTKEBAMBNQbIWyIHjx4+radOmatasmWbNmqXk5GQ1bNhQHTp0UIUKFbR69WoNHTpUpUqV0po1a3K7uDdVZh9YXVlKSoqGDBmiO++8U1OnTlV8fLxq1qypzp0766677lJcXJxefPFF3XnnnXrttddyu7i4BRlj1L59e3344YfKly+funTpol69eumee+7J9jomTZqkMmXK6IUXXtDWrVtVpUoVderUSfXq1dPJkyc1Y8YM1apV66pJoWeeeeYf1WPhwoX6+eef/9E6ruajjz5SUlJSptM/+OCDG7btf6MlS5boyy+/1IABA1SsWLEM08+ePatWrVqpRYsW+vjjj5UnTx61atVKjRs31t9//63XX39dlStX1n/+8x8ZY3KhBre+e+65R/fdd5+mT5+u3bt353ZxrovQ0FD16tUr03/Nmzf/x9v4tyTxb4aoqCj16tVLPXv2VLNmzRQeHq7Vq1frhRde0B133KEOHTro6NGj1217t+JzXnq9e/eWzWbTrFmzcrsoAABk6eZ0TwH+Bc6cOaN77rlHO3fuVPny5fXOO++oXr16DvNcvHhRs2fP1pgxY3T48OFcKimy6/7779enn36qwMBATZ8+XQ888IDc3d2t6cYY/fjjjxoxYoT++OOPXCzprWfp0qVKTk5W0aJFc7souWr//v1au3atihcvrk2bNuW4V+gzzzyjl156SZ6ennrllVc0YMAAeXt7O8zz66+/6j//+Y927drldB1+fn766aeftGjRomtKpvj5+SkhIUFPP/20fvnllxwvn5UaNWooNjZWX331lTp16pRh+urVq7Vjxw7VrFnzqj2EcdmQIUPk4+PjNEmflJSkZs2aac2aNSpZsqTmzp2runXrWtONMfrwww/Vr18/TZgwQYmJiZoyZcrNLP6/xrhx47Rw4UI9/fTTmj9/fm4X5x8rX748iS4X8swzz2RInKakpOizzz7T0KFDNX/+fG3btk2rV69Wvnz5cqeQAADgmtCzFsimJ554Qjt37lR4eLhWrVqVIVErSd7e3nrkkUe0ceNGVahQIRdKiez64IMP9Omnn8rT01OLFy9W7969HRK10qWfGjZr1ky//vqrunTpkkslvTWVLl1a5cuXl6enZ24XJVfFx8dLkkqWLJnjRO3SpUv10ksvSZI+/fRTDRs2LEOiVpLuuusuLVmyRMOGDXO6HvsQAyNGjLimXpLt2rVTWFiYfv31Vy1YsCDHy2flwQcflJR579n333/fYT5c3Y8//qjff/9dbdu2VYECBTJMHzdunNasWaOgoCAtW7bMIVErXbruPfDAA/r0008lSVOnTtWSJUtuStn/bapXr64qVaroq6++YkgY3BQeHh7q3r271q5dq4IFC2rHjh0aPnx4bhcLAADkEMlaIBv27t2rjz/+WJI0ZcoU5c+f/6rzh4aGqly5chnin3zyiRo3bqz8+fPL29tbJUqU0IMPPphpj7j0435+9dVXatSokfLnz+8wvqR9zDJJmjlzpurUqaO8efNmGC/00KFDGjp0qCpUqCA/Pz8FBASoZs2aeu2115SSkpJpXX766Sd16tRJxYoVk7e3t4KDg1WzZk2NGTNGJ06ckCQ1aNBADRs2lCQtX77cYSw1Z+M9Ll26VO3bt1fhwoXl5eWlkJAQtWvX7qq99rZt26ZOnTqpYMGC8vX11Z133qlXXnlFqampmS6TGWOMXnjhBUnSY489ptq1a191fk9PT9WpUydDfO3atercubOKFCli1SM6Olo//vij0/Wk/wnezp071aVLF4WEhChPnjyqWbOmvvrqK2veNWvWqHXr1goODpavr6/q1KmjpUuXOl1v+nPg3XffVfXq1ZUnTx4FBQWpZcuW+vXXX50ut23bNo0ZM0Z169ZV0aJF5eXlpQIFCqhJkyb67LPPnC6T/meQCQkJGj16tHVOpT/WmY1Ze+bMGY0cOVKVKlVSnjx55O3trSJFiqhu3boaPXq0kpOTM2xzx44d6tOnj0qUKCFvb2/lz59fjRs3zrSM9vEVx44dq2PHjql///4KCwuTl5eXwsLC9MQTT+j06dNOl81Kdo+5fbzT+vXrS8rYLrKTuHn++eclSa1bt1a7du2uOq/NZnP6BZIkPfLIIypTpow2btxoXcdywsfHR88995wk6dlnn72mNnc1lSpVUo0aNbR48WIdPHjQYdq5c+f02WefqVixYmrWrNlV13Py5Ek9++yzuuOOO6xrXPXq1TVp0iQlJiZmuty3336r+vXrKyAgQHnz5lW9evUc2mJmTp06pTFjxqhq1aoKCAiQn5+fKlWqpOeff14JCQnZq/z/LVmyRNHR0QoNDZWnp6fy5cunsmXL6v7778/x8BP2IVuc/Yz877//tqaPGjVKJUqUyHQ9rVq1UuvWrSXJul7apf+p+smTJzV48GCVLl1a3t7eDj39UlJSNG3aNFWqVEk+Pj4KDg5Whw4dtGXLlizrsWvXLj366KMqXbq0fHx8lDdvXt1777368MMPnc7foEED6964YsUKRUdHKzg4WG5ubg69QRMTEzV58mTdddddCgoKko+Pj8qVK6ennnrKuqc5M2fOHNWsWVN+fn7Knz+/mjdvrhUrVmRZj969eystLU1vvvlmlvM680+eG5YtW6ZmzZopX7588vX1VbVq1TRnzpxrKkdO/frrr/Ly8pKvr682btyYYfrmzZvl5+cnT09PrVq1yip7nz59JEmzZ8/OcjzcefPmqXnz5goODpaXl5eKFi2q+++/3+l4renHoE5NTdWUKVMUGRkpf39/6/6Z/v6WnJysl156SXfccYd8fX1VoEABtW/fPtMx7JcsWaInnnhCVatWVcGCBeXt7a1ixYqpS5cuufKLgOLFi2vcuHGSLp27f/31l8P0tWvX6qmnnlKtWrVUqFAheXl5KTQ0VNHR0U6/nMnuc96xY8c0Y8YMtWzZUiVLlpSvr68CAwNVo0YNvfTSS7pw4YLT8u7evVsPPvigSpYsKW9vb/n7+6tEiRK67777NHPmTKfLZPcaYT/2s2fPliT16dPHofxjx47N1j4FAOCmMgCyNH36dCPJBAUFmZSUlBwvn5aWZnr27GkkGQ8PD9OoUSPTtWtXExERYSQZPz8/8/3332dYrkSJEkaSGTBggJFkatSoYbp162bq169vfv75Z2OMMZKsedzc3Mw999xjunXrZmrXrm327dtnjDFm+fLlJl++fEaSCQ8PN61btzZRUVFWrFmzZiYpKSnD9p944glr/VWrVjVdu3Y1LVq0MKVKlTKSzLJly4wxxkycONFERUUZSSY0NNT06tXL+jds2DCHdQ4bNsxIMm5ubqZWrVqmU6dOpnbt2sZmsxl3d3fzwQcfZCjHihUrTJ48eYwkU6pUKdO1a1fTpEkT4+npaTp06GDtp7i4uGwdj02bNln1Wr9+fbaWudI777xj3NzcjCQTGRlpunXrZu6++25rvWPHjs2wTK9evYwk88QTT5g8efKYcuXKma5du5o6deoYScZms5nPP//cLFiwwHh6eprIyEjTpUsXU6VKFevcWbFiRYb12rc5ZMgQY7PZrHPgzjvvtJabP39+huX69u1rJJny5cubqKgo06VLF1OnTh2rXkOGDMmwzLJly4wkU7t2bVOzZk2TJ08e06JFC9OlSxfTpEkTaz5nx+T8+fNWmYKDg010dLTp2rWradCggSlUqJCRZE6dOuWwvW+//db4+PgYSdb+atSokXF3dzeSzIMPPpihjGPGjLGmFStWzISGhpr27dubli1bmrx58xpJpmbNmk7P+avJyTE/duyY6dWrV6bt4tixY1fd1qlTp6xtffHFFzkqp529XH/++af59NNPjSRTsmRJc/HiRYf5Spcu7dCe7ez7sW/fviY1NdU6du+8847DfHPnzjWSTP369XNUPvs5smLFCvPGG28YSeb55593mOf99983ksx//vMfExcXZyQZd3f3DOvas2ePtb7g4GDToUMH07p1axMQEGAkmWrVqpmTJ09mWG7KlCnWfqpVq5bp1q2bqVGjhpFkhg4daiSZEiVKZFhu69atJiwszEgyhQsXNs2bNzfR0dEmNDTUul6ePn3aYZmZM2caSaZXr14O8VmzZhmbzWZsNpupXbu26dKli2ndurWpVq2acXd3N4MGDcr2Pk1MTDTe3t7G09PTJCQkZJj+5ZdfWvU9evRoluubN2+edb1OXx97Xe677z5TsmRJky9fPtO6dWvTqVMn06NHD2OMMampqaZt27ZGkvHy8jLNmjUzXbp0MeHh4cbHx8c8/vjjTveHMcZ89tlnVrsvX768adeunWnUqJF1H+jTp0+GZerXr28kmccff9y4ubmZihUrmq5du5pmzZqZjz/+2BhjzMGDB02lSpWMJJM/f37TpEkT065dO+vcCQ8Pt+6b6Q0cONDaD/fee6/p2rWrqVixonFzczODBg266vn/+++/G0kmIiIiy/2d3j99bhg1apSx2WymevXqpmvXruauu+6yjv3UqVNzVBb7tSCnbXzy5MlGkilbtqw5e/asFT979qxVj0mTJlnxYcOGmbp16xpJpnTp0g7XzIkTJ1rzJScnm86dOxtJxtvb29x9992mU6dO1r3S19c3w76xXz+KFy9uWrdubby8vEzjxo1Nt27dTOXKlY0xl+9vd999t2nSpInx8/MzzZs3Nx06dLDae1BQkNNnjdKlSxsvLy8TGRlpWrdubdq3b28qVqxoHb958+ZlWCaza0JW7Mfxymv2lU6dOmVsNpuRZP773/86TGvcuLFxc3MzlSpVMi1btjSdOnUy1apVs9Y9bdo0h/mz+5xnvx8ULVrU1K9f33Tt2tU0btzY+Pv7G0mmTp065sKFCw7r3rJliwkMDLTu8+3btzedOnUyderUMf7+/qZKlSoZ6paTa4T9fmy/19WtW9eh/AsWLMjejgcA4CYiWQtkwwMPPGAkmUaNGl3T8m+++aaRZAoWLGg2bNhgxdPS0qwPQUFBQRk+PNs/dLm7u5uvvvrK6brtD9aBgYHml19+yTD98OHDpkCBAsZms5k33njDpKamWtOOHz9uGjVqZCSZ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nTtXc+fOtV7+2KhRIz3wwAOZnsfO2K+Dmd1rChYsKCn7ScP097z056RdZtcB+74tWLCgdV27krP9e+LECeuak51z/sSJExkSdlndC0eNGqVRo0Zddb3243bixAnrOpHT8yQ9+/E4depUlvNK1+e54Xpe/+zKly/v8LK27KpRo4bGjBmj//znP5IufdmT1Ys9M2M/jkuXLs3Rs4RdSEiI0y/x0stq3128eDHDtHHjxumFF15w+pJMu8zupzfS8ePHJSlDYvzdd9/VkCFDdP78+UyXvZby7t69W+3atbMS1NlZ75NPPqmVK1dqyZIlat68uTw9PVWlShXde++96tq1q/VFr3R9rhEAANwKSNYC2VC9enXNnTtXv/322zUl9/4pX1/fa57H3quiY8eOypMnz1XXcb16Y12tHIUKFVJUVNRV57UnFG4Ue8/epKQkbdq0SdWqVbuh27tS+oTktUy/Vul7yR08eFBdunRRYmKinnrqKfXo0UPh4eHy9/eXm5ubFi9erKioqEx71mXnnHTmxRdfVL9+/fTNN99o5cqVWrVqlWbOnKmZM2eqZs2aWrZsWZbnaXbdqP14M0RGRsrNzU1paWlat27ddUvWRkZGqmvXrvrvf/+r5557Tq+//nqO1zFhwgR98803ev311zVo0KDrUi7pUs+v3r17a8yYMerVq5eOHDmiRx555JrPtRvFfi3LrCdveiVKlMhyfRUqVNDOnTu1ePFi/fTTT1q9erVWrFihn376Sc8995zef//9THt1XikoKEhS5kkW+7UvLi5Ox44dc5qATW/t2rWSLrWlyMjIDNOv97FJ36s4O7+a8Pb2znaZ7Ou+5557rERnZu64444st50T9iR6vnz5rut6r8aVrn8XLlzQ559/bv29Zs2aa16X/TiWKVNGdevWveq85cuXzxDLzjmb0303f/58jR07Vv7+/nrttdfUqFEjFSlSRL6+vrLZbHr22Wc1ceLELHuqX2+nTp1SXFycJKlSpUpWfP369Xr00Ufl7u6ul156SdHR0SpevLj8/Pxks9n0zjvv6NFHH72m8nbs2FFbt25Vq1at9NRTT6lixYoKDAyUp6enkpKSnLZZPz8//fjjj1q3bp0WLVqk1atXa/Xq1YqNjdWUKVP0+OOPW/eq63GNAADgVkCyFsiGVq1aaejQoTp9+rS+/vrrHA0NYP9G394bwFkvGXtPkRvx7X9YWJh2796tp59+WjVq1MjWMvZeJbt27ZIx5rr0rrUnmwoUKJCjnjn2fbJv3z6n00+fPp2jXrWSVLlyZZUsWVJxcXGaPXt2jpO1RYsW1Z49e7R3717deeedGabbj6ePj881/czzWsXFxalq1aoZ4vZ9V6xYMSv2zTffKDExUe3atbN+2p6efUiMGyE8PFxPPPGEnnjiCUnSunXrdP/992vdunWaNGmSxo0bJ+nSft6xY4e1P6905swZ66f4N7rnzM0+5vny5VO9evW0fPlyzZ49W+3bt//H67R7/vnn9cUXX1g9q3KqQoUK6t27t95//32NHj1ajRs3vm5l6927t8aNG6dvvvlGUtZDIEiXj31m50n6aenPE/sx3bdvn9PkXGbXnLCwMO3YsUN9+/bN1hA12eHh4aGWLVtaQ6CcPXtWU6ZM0bhx4/Too4+qXbt22foSw96jO7Pe8o0aNVJAQID+/vtvzZkzR8OGDbvq+ubMmSPp0i8z7Ing7LDv5+PHj+vcuXNOe9c6278FCxaUr6+vEhMT9corr1zXL+7s96A2bdpo+PDh2VqmQIEC8vb21sWLF3N8nqRnPx7Z7cme288N19vgwYO1ceNG1a9fXwcOHND8+fM1Y8YMDRw4MMfrsh/HcuXKXVMv3xvhs88+kyS98MILeuSRRzJMv5H306v5+OOPZYyRp6enGjZsaMU///xzGWP0xBNP6Kmnnsqw3LWWd8eOHdq8ebNCQkK0YMGCDMONZLXemjVrWr1oU1JS9OWXX6pnz55644031LFjRzVs2PCGXiMAAHAlrvO1O+DCSpcurW7dukmShg0bluVYjUePHrXG5CpWrJjVi8fZBwtjjBVP/zB9vbRo0ULS5Q8T2VGjRg0VLFhQx44d05dffpmtZby8vCRdesB2pmbNmipYsKC2bdt21Z/HXal+/fqSLpXf2c8L7cmEnLD3dJGkN9980+o9lpmUlBT9+uuv1t/28fAy+6BoH2uzXr16TsdGvFHmzp171bi93JKsc9hZzz9jjD7++OPrX8BM1KxZU48//rgkaePGjVbcXt7Zs2c7Xc6+n8uWLXvDExa5ccztPxn++uuvtWDBgqvOa4yxxtbMSqlSpfToo48qOTnZ2kZOjRs3Tr6+vpozZ06O2nNWihcvrjZt2qhAgQK66667svVTafuxWbRokdOf92/YsEEbN250GJNUunxt+eijj5yuN7Nry7VcU3MqMDBQY8eOVVBQkBISErRr165sLWf/4mnbtm2Zrrd///6SLiXt7UPeOPPtt99aSXP79TK7ihUrZo1l6+xacvHiRYeelnbu7u5q2rSppOu/f+3HzZ6oyg4PDw+r92Zm50lm1127tLQ0bd++XZIyHa/9Srn93HA9/fe//9Xbb7+t0NBQffLJJ/rss8/k7e2tJ598UrGxsRnmz+pZonHjxvLy8lJMTMw1DU11I1ztfnr06FH9+OOPN7tIio+P19ixYyVd+hIsfS/6q5X3woUL1pj1V8rq2NjXW6RIEaf3wQ8//DDb5ffw8FDHjh2tX2LZnw3+yTUiq/IDAOBScuW1ZsAt6OTJk9bbrStUqGC9wTy9ixcvmvfff98UKVLELFiwwIrb3x5esGBBhzcMp6Wlmeeee85IMkFBQebo0aMO67O/1TkuLi7Tcun/bwXOzJ9//mmCgoKMu7u7eeWVV8zFixczzLN3714zd+5ch9jUqVOtMi9fvjzDMmvXrnV4s/r+/fuNJBMSEmKSkpKcluXVV181kkzZsmWd7r+UlBSzdOlS88svv1ixhIQEU7RoUSPJDBs2zKSmplrTtmzZYoKDg619cLX95EzHjh2NJBMYGGhmzZplUlJSHKanpaWZpUuXmpo1a5pBgwZZ8c2bNxsPDw9js9ky7LcffvjBeHt7G0nmhx9+cJiW1ZuI7W8zz+wNz5mdD/b6+/r6Zlh2ypQpRpIJCAgwhw8ftuLz5883kkyxYsXMoUOHrHhKSooZOXKktc4r3/qc3bdBOyvr/PnzzfLlyx2OoTHGJCUlmebNmxtJ5oknnrDiR44cMYGBgdYbz9PS0qxpv/32m8mfP7+RZN555x2H9dnfXD5mzBinZbuWN1pf6zH/p2/PHjZsmJFkvLy8zOTJk82FCxcyzBMbG2uaNm1q2rRp4xC3H8P07dTur7/+MgEBAcZmsxlfX1+n5519P/bt29dp2Z566ikjyfj5+V1THe3niLNrgTP2t7m7u7tnmFa7dm0jybRp08acP3/eih87dszUrFnTSDLdu3d3WGbDhg3G3d3duLu7m/nz5ztM++9//2tsNpuRZEqUKOEw7dy5c1bZn3rqKXP27NkM5Tl8+HCG89LZm9/Pnz9vJk+enOHab4wxP//8s1VfZ9OdSUxMNN7e3sbT09MkJCQ4nefChQumRo0aRpIpWbKkWbVqlcP0tLQ0M3fuXOu4pm+TV6vLlWbMmGEkmcKFC5vt27db8ZSUFDNgwADr/LxyHevXrzdeXl7Gz8/PzJo1K8P1wphL1/4vvvjCIZbV9TM1NdU6F3r16uV0n548edK8+eabJjk52Yp9/fXXRpLx9/fPsK9eeumlTK+Vdps3bzaSTEREhNPpmblRzw1Z3YecsV8LctrGd+zYYfz9/Y2bm5tZsmSJFX/ttdes8+/UqVMOyyxfvtxIMpGRkZmu135drFWrltm8eXOG6RcuXDBfffWVw3lnv35c2Z7Ty8712tkz18CBA40k07JlS4dnrNOnT1v3Nmf3pOy0o6uVwdm5npycbD7++GNTqFAhI8lUrFgxwz62PxdERkY6XL8SExNNnz59Mm2bWT3nHTt2zLqmXlm2r7/+2rpPXrn/Xn/9dbNjx44M6zt8+LApVqyYkeTQ3q/1GjFu3DgjyQwePDjD/AAAuBqStUAO/PXXX6ZBgwbWw2bJkiVNmzZtTLdu3UyjRo2Mv7+/lfxbs2aNtVxaWpp54IEHjCTj4eFhGjdubLp162bKlStnJdm+++67DNu7HslaYy59+ClYsKD1kN2oUSPTo0cP06pVK1O6dGkjydSuXdthmbS0NNOvXz9r/ZGRkaZr166mZcuWplSpUk4/KNgTAOXKlTM9evQwffv2NU8//bTDPE8++aS1zjvuuMO0adPGdO3a1TRo0MAEBQUZSebNN990WCYmJsZKHJQuXdp07drVNG3a1Hh6epr27dtnaz85k5SUZAYMGGAlZQoUKGCaN29uunfvbu677z5TuHBhK1ny+uuvOyz79ttvGzc3NyPJVKtWzXTv3t3UrVvXWtfYsWMzbO9GJ2sHDx5sbDabuffee023bt1MpUqVrPJ//vnnDsskJyeb6tWrW0mI++67z3Tu3NmUKFHCeHp6mqeffvq6J2sHDRpkJR+aNm1qevToYVq3bm1CQkKMJFO0aNEMicVvvvnG+Pj4GEmmfPnyplu3bqZx48bGw8PDSDJ9+vTJsO0bkaw15tqO+T9N1hpjzAsvvGA8PT2tpHuTJk1M9+7dTevWrU14eLh1/K9sa1dL1hpjzNixY615riVZe+rUKZMvX74sk1WZuZ7J2j179ljrCwkJMR07djRt2rSxkv3VqlUzJ0+ezLDcpEmTrPLXrl3bdO/e3UroDRkyJNPkzu+//27t+6CgIHPvvfea7t27m7Zt25qKFSsam81mQkNDHZZxlpg5deqUkWTc3NxMlSpVTMeOHU23bt1MnTp1rPNq9OjR2do/dq1btzaSnN5T7K5MIlWqVMl07tzZtGvXzkqOuLm5maeeesrhS5Kr1eVKqampJjo62vqyISoqynTt2tWULFnS+Pj4mMceeyzTdXz22WfWNb9YsWKmWbNmpkePHqZFixZW+bp06eKwTFbXT2OMOXjwoKlataqRZPLkyWPuvvtu07VrV9O+fXtTtWpV4+7ubiSZxMREh+X69+9v7ZMGDRqYbt26mTvuuMO4ublZ17XMzn97Yuypp57KtFzO3Kjnhn+SrA0NDTW9evXK9N9jjz1mLZOQkGDdg5xdi+1flrZr184hfvHiRVOkSBHruaNnz56mb9++ZtKkSdY8ycnJpnv37tYxiYyMNB06dDBdunQxdevWNXny5DGSzPfff28tcyOTtXv37rWeX4oWLWo6dOhgWrdubfLmzWsKFy5sHnzwwRuSrI2KirL2fefOnU39+vVNQECANb1jx45Ov5Q4deqUdZ4UKFDAtG3b1nTo0MGEhISYgIAA65x2Vq6snvPsy7q5uZn69eubbt26mWrVqhlJDl8Ep1elShXrmTo6Otr06NHDNGvWzPoisVGjRg5foBhzbdeITZs2GTc3N+Pm5maaNGli+vTpY/r27Wu++uqrHO1/AABuBpK1wDX4/vvvTc+ePU2ZMmWMv7+/8fT0NIUKFTJNmzY106ZNMydOnHC63Mcff2wlJT09PU1YWJjp3bu30x4Fxly/ZK0xlxLNo0aNMtWqVTMBAQHGy8vLFCtWzNx9991mzJgxTnun2Ovapk0bExoaajw9PU1wcLCpVauWGTduXIZ67t+/33Tv3t0ULlzYSqY5+2C0atUq06NHD1OiRAnj7e1tAgICTEREhGnbtq157733nCZVtmzZYtq3b2/y589vvL29TYUKFczEiRNNcnLyNSdr7bZu3WoGDRpkqlSpYoKCgoyHh4fJly+fqV27tnn22WfNrl27nC7366+/mo4dO5pChQoZDw8PU6BAAXPfffeZxYsXO53/RidrjbnUG6tq1arG19fXBAYGmubNm2foDWb3999/m2effdaUK1fO+Pj4mJCQENO2bVsTGxub6YfWf5Ks3bBhg3nmmWfMPffcY4oWLWq8vLxMcHCwqV69upkwYYI5fvy403Vt27bN9OrVyxQrVsx4enqaoKAg07BhQ/PJJ584nf9GJWuNyfkxvx7JWmOM2bdvnxkxYoSpWbOmKVCggPHw8DB58+Y1kZGRZtCgQea3337LsExWydq///7bhIaGXnOy1hjHZGduJmuNMebEiRNmxIgRpkKFCsbHx8f4+fmZyMhI8+KLL2bay9QYY7766itzzz33mDx58hh/f39z9913m3nz5mWZ3Dl79qyZNGmSqVOnjnVNL1y4sKlZs6Z58sknzerVqx3md5aYSU5ONm+99Zbp1q2bKV++vMmbN6/x9fU1pUuXNh06dDBLly7N1r5Jb/HixUaS6dy5c5bzLly40HTt2tUUL17c+Pj4GH9/f1OuXDnz2GOPZXpPyKwuziQnJ5vJkyebihUrGm9vb1OgQAHTpk0bs3HjxizXERcXZ4YMGWLuvPNOkydPHuPj42NKlChhGjRoYF588UXzxx9/OMyfnWStMZd6Xb711lumYcOGVlsKCQkxVatWNf3798/QO97ugw8+MNWrVzc+Pj4mb968pkmTJmbZsmVZtvEqVaoYNze3a74/Xe/nhn+SrM3qX968ea1l+vbtayXanPV8PH36tPXF77Rp0xymbdmyxbRu3doEBwdbX5A527/fffedad++vSlatKh1b6hQoYLp2rWr+fjjjx162d/IZK19/T169DDFixc33t7epkSJEqZfv37myJEjmd6T/mmy1v7PZrOZgIAAExYWZpo1a2ZGjhxptm3bdtV1HDt2zDz++OOmdOnSxtvb2xQpUsTcf//9Zvfu3VctV1bPeWlpaeb999831atXN/7+/iZv3rzmnnvuse7Xzvbft99+ax577DETGRlpgoODrefTBg0amNmzZ2f6a62cXiOMMWbBggWmbt261i9LrvasAABAbrIZc5NfTQoAuK7sL4Djcg7AGKPKlStr9+7dOnDgAC/gyUXr169XjRo11K5dO82fPz+3iwMAAIBbBC8YAwAA+Jew2WyaMmWKLl68qBdffDG3i3NbGz16tLy8vPTSSy/ldlEAAABwCyFZCwAA8C/StGlTtW3bVq+//roOHDiQ28W5La1cuVLfffedBg0apLJly+Z2cQAAAHALYRgEALjFMQwCAAAAAAD/Dh65XQAAwD9DkhYAAAAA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f/Xt21dPPvmkfvrpJ/3+++/q3bu33NwupbkiIiLUo0cP9ezZU/Pnz1dcXJzWrl2riRMnauHChdnaRlxcnEaMGKFffvlF+/fv1+LFi7V7925r3NrRo0drzpw5GjdunLZu3art27frk08+0ciRI7Ndj/79++vkyZPq1q2b1q1bpz179uiHH35Qnz59rARleHi41qxZo3379un48eNWr9w//vhDGzdu1JEjR5SYmKiNGzdq48aNVq/PZcuW6b777tPAgQPVoUMHHTlyREeOHLFebiZdGgog/XIHDx7Uxo0b9ccff2S7DvHx8Ro6dKh27typ//73v3r11Vc1aNAgSdk7DoMHD9YPP/yguLg4/fbbb1q2bJm1j0uUKCGbzaZvv/1Wx44ds3rJvvbaa9ZYxem5u7vro48+UpUqVdSoUSMdOXJEAQEBGj58uIYMGaLZs2drz549+u233/Tqq69q9uzZV61b2bJlNX/+fG3cuFGbNm1S9+7drf0vSd9++61mzJihjRs3av/+/ZozZ47S0tKs4TiuFclaAAAAAAAA3FJefvll1atXT9HR0WrSpInuueceVa9e3Zo+c+ZM9ezZU8OGDVO5cuXUtm1brVu3zuqJmxU/Pz/t2LFDHTp0UEREhB555BH1799fjz76qCQpKipK3377rRYvXqyaNWvqrrvu0tSpU1WiRIls16FIkSJatWqVUlNT1axZM1WqVEmDBw9WUFCQlXgePny43N3dVbFiRQUHB1vjpT700EOKjIzU22+/rV27dlk9gA8dOiTp0gvXEhISNHHiRBUuXNj6l77H56FDh6zlDh8+rFdeeUWRkZF66KGHsl2Hnj17KjExUbVq1VL//v01aNAgh168WR2H1NRU9e/fXxUqVFDz5s0VERGhN954Q5JUtGhR60VuoaGhGjBggCTp+PHj2rNnj9PyeHh46L///a/uuOMONWrUSEePHtX48eM1atQoTZw40drOwoULVbJkyavWbcqUKcqXL5/uvvtuRUdHKyoqStWqVbOmBwUFaf78+WrUqJEqVKigt956y9r2P2Ez6QfjyGU///yzXn75Za1fv16HDx/WggUL1LZt26suExMTo6FDh2rr1q0KCwvTyJEj1bt372xv8+zZs8qbN6/OnDmjwMDAf1YBAAAAAABwS7td8gQXLlxQXFycSpYs6TDGKoDrLyftzaV61p4/f15VqlTR66+/nq354+LidN9996lhw4bauHGjBg8erIceekg//PDDDS4pAAAAAAAAAFxfLvWCsRYtWqhFixbZnv+tt95SyZIlNXnyZElShQoVtHLlSk2dOlVRUVE3qpgAAAAAAADAv1Z8fLwqVqyY6fRt27Zle0gJ5IxLJWtz6pdfflGTJk0cYlFRURo8eHDuFAgAAAAAAAC4xRUpUkQbN2686nTcGLd0svbIkSMKDQ11iIWGhurs2bNKTEyUr69vhmUuXryoixcvWn+fPXtWkpSSkqKUlBRJkpubm9zc3JSWlubwljd7PDU1VemH+s0s7u7uLpvNZq03fVyS9Wa/rOIeHh4yxjjEbTab3N3dM5Qxszh1ok7UiTpRJ+pEnagTdaJO1Ik6USfqRJ2yrtOVdQNuRx4eHipTpkxuF+O2dEsna6/FxIkTNW7cuAzxDRs2KE+ePJKk4OBglS5dWnFxcTp27Jg1T7FixVSsWDHt2rVLZ86cseKlSpVSSEiIfv/9dyUmJlrx8uXLKygoSBs2bHC4AVWuXFleXl6KjY11KEONGjWUlJSkzZs3WzF3d3fVrFlTZ86c0Y4dO6y4r6+vqlSpouPHj2vv3r1WPG/evKpQoYIOHTqkAwcOWHHqRJ2o0+1Vp4V7t+j7s/Eq5RWomnlCrPiR5AQtP3dId/rk1x2++a343otntS7hqGr6haiU9+WXKGxNPKnfL5xUff8iKuTpZ8XXnT+qvUln1SKwuALdvaz48r8P6UhKgjoElZKH7fKw6N+fiVdCWoo65CvlUKchHXrc1sfpdqtT73fnqWJIkO4ICbLicaf+VuzBE6pRtIBK5guw4luPnta2o6d1b3ioQv0vf/kae/C44k6dU1SZIgr0uXzu/bzvL/11LlHtKhSXh/vlc++H3QeVkJyidhUd38q7YNt++Xl6KKpsUSuWkpqmZx7uddsfJ+pEnagTdaJO1Ol2r9P58+cFALnFZtJ/neRCbDabFixYoLZt22Y6z7333qtq1app2rRpVmzmzJkaPHiwwwU5PWc9a8PCwnTixAnrLY9840idqBN1utXrVPe955QqI5sk93TvkjQySpWRm2xyk82Kp8ko7Spxd9lkSxdPVZqMlGnc44r3V6bo0n66Mv7Lo2OzXad/43G63ep095MT5GaT3GzpzjEjpRkjN5tNbpfDSjNGaUZyt9mUbnalpplL514mcY/0K5GUknap3tmNr3pl5G1/nKgTdaJO1Ik6UafbvU5nz55VgQIFdObMGStP8G+Uk7fTA/hnctLebumetXXq1NF3333nEPvxxx9Vp06dTJfx9vaWt7d3hriHh4c8PBx3h/1CfiX7zSa78SvXey1xm83mNJ5ZGXMap07UKbM4dbo165SqSw+fRpcTpenZk7DZjV9aX/bjzrbpLG77f7btdj1OWZXx31gne3I2Y/xScvZKqcY4O8Uyjac4W0kO4xwn6iRRp8zKmNM4daJOEnXKrIw5jVOnm1enzOoAADdDxqtZLjp37pw2btxoDWAcFxenjRs3Kj4+XpI0YsQI9ezZ05q/X79+2rt3r5566int2LFDb7zxhj777DMNGTIkN4oPAAAAAAAAANfMpZK1sbGxioyMVGRkpCRp6NChioyM1OjRoyVJhw8fthK3klSyZEktXLhQP/74o6pUqaLJkyfrvffeU1RUVK6UHwAAAAAAAACulUv17W/QoIHDuDFXmjVrltNlNmzYcANLBQAAAAAAALieWbNmafDgwTp9+nRuFyVb759C1lwqWQsAAAAAAIDcVXvo+Ju6vTVTRt3U7d0ImSVNe/furdmzZzvEoqKitGjRIuvvkydP6oknntA333wjNzc3dejQQdOnT5e/v//NKHqWwsPDNXjwYA0ePDi3i3JbIFkLAAAAAACcGvfzg7ldhCyNufeD3C4CcllSUpK8vLxyuxiZat68uWbOnGn9feWL73v06KHDhw/rxx9/VHJysvr06aNHHnlEH3/88c0uqktx9eN6o7jUmLUAAAAAAADA1TRo0EADBgzQ4MGDVbBgQUVFRen3339XixYt5O/vr9DQUD3wwAM6fvy4tcy8efNUqVIl+fr6qkCBAmrSpInOnz8v6VLv17Zt2+qVV15R4cKFVaBAAfXv31/JycnW8hcvXtTw4cNVtGhR5cmTR7Vr11ZMTIwkKSYmRn369NGZM2dks9lks9k0duxYa1lvb28VKlTI+pcvXz5r2vbt27Vo0SK99957ql27tu655x69+uqr+uSTT3To0KFs75Mvv/xSZcuWlY+Pj6KiovTnn386TP/qq69UrVo1+fj4qFSpUho3bpxSUlIkScYYjR07VsWLF5e3t7eKFCmigQMHWvt6//79GjJkiFW37BozZowKFy6szZs3S5JWrlypevXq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UVGSpAoVKqh58+Z6+OGHtXbtWq1atUoDBgxQ165drfFxs+Lp6aknnnhCa9as0fr169W7d2/dddddVvJ29OjRmjNnjsaNG6etW7dq+/bt+uSTT6yxYGfNmqX3339fv//+u/bu3asPP/xQvr6+1vi+4eHh+vnnn3Xw4EEdP35cknTw4EGVL19ea9euzVCedu3aae7cuerTp4/mzZsnSXr66ae1evVqDRgwwOr1/NVXX2V4wdiVypYtq/j4eH3yySfas2ePZsyY4dBrNjExUQMGDFBMTIz279+vVatWad26ddk+tq6IZC0AAAAAAABuWUWKFNGqVauUmpqqZs2aqVKlSho8eLCCgoLk5uamwMBA/fzzz2rZsqUiIiI0cuRITZ48WS1atMj2NmbOnKmePXtq2LBhKleunNq2bat169apePHikqS7775b/fr1U5cuXRQcHKxJkybJ3d1dmzdvVuvWrRUREaG+ffuqevXqWrFihby9va11f/TRRypfvrwaN26sli1b6p577tE777yT7bL5+fnp6aefVvfu3VW3bl35+/vr008/taZHRUXp22+/1eLFi1WzZk3dddddmjp1qpWMDQoK0rvvvqu6deuqcuXKWrJkib755htrPN7nnntO+/btU+nSpRUcHCzp0kvNdu7cqYSEBKdl6tixo2bPnq0HHnhA8+fPV+XKlbV8+XLt2rVL9erVU2RkpEaPHp1lQrp169YaMmSIBgwYoKpVq2r16tUaNWqUNd3d3V0nTpxQz549FRERoc6dO6tFixYaN25ctvefq7EZY0xuFyI3nT17Vnnz5tWZM2ccBicGgFtZjbdGZT2TC4jtNz63i4CbqPZQ1z/ea6bcGm0HAHLTfdFjcrsIWVr4jet/SL9VnteiKx7M7SJkacy9H1zX9d0ueYILFy4oLi5OJUuWlI+PT24XB/hXy0l7o2ctAAAAAAAAALgAkrUAAAAAAACAC2rRooX8/f2d/pswYUJuFw83gPNX5AEAAAAAcIu6FYbeUURuFwDAreC9995TYmKi02n58+e/yaXBzUCyFgAAAAAAAHBBRYsWze0i4CZjGAQAAAAAAAAAcAEkawEAAAAAAADABZCsBQAAAAAAAAAXQLIWAAAAAAAAAFwAyVoAAAAAAAAAcAEeuV0AAMDta9zPD+Z2EbI05t4PcrsIAAAAANJp0KCBqlatqmnTpuV2UW6o3r176/Tp0/ryyy8luUa9Y2Ji1LBhQ506dUpBQUG5Vg5JCg8P1+DBgzV48OBcLcf1RrIWAAAAAAAAlhpvjbqp24vtNz5H88+fP1+enp7Zmnffvn0qWbKkNmzYoKpVq15D6VxHTuotuVZiNSdcISmdm0jWAgAAAAAA4JaRP3/+XNlucnJyjpKl11tu1ft2kZSUJC8vr9wuBsla4Hrgp9wAAACujec1APj3SN/zMjw8XI888oj++OMPff7558qXL59GjhypRx55RJJUsmRJSVJkZKQkqX79+oqJiZEkvffee5o8ebLi4uIUHh6ugQMH6vHHH5d0uUfuJ598ojfeeENr1qzRW2+9pZiYGJ0+fVq1atXS9OnTdfHiRQ0dOlTPPvusRowYoffff19+fn4aP368+vTpY5X5zz//1LBhw7R48WK5ubmpXr16mj59usLDwyVJqampevLJJ/XBBx/I3d1dffv2lTEm03pL0ty5czV9+nTt3LlTefLkUaNGjTRt2jSFhIRo3759atiwoSQpX758kqRevXpp1qxZSktL00svvaR33nlHR44cUUREhEaNGqWOHTtm+xisWrVKI0aM0K5du1S1alW99957uvPOO63pK1eu1IgRIxQbG6uCBQuqXbt2mjhxovLkySNJeuONNzR16lT9+eefyps3r+rVq6d58+apd+/eWr58uZYvX67p06dLknV8svLee+9p+PDh+uKLL9S4cWP9/vvvevLJJ7VixQrlyZNHzZo109SpU1WwYEFrf955553y8PDQhx9+qEqVKmnZsmWaMmWKZs6cqb179yp//vyKjo7WpEmT5O/vL0nav3+/BgwYoJUrVyopKUnh4eF6+eWX1bJly2zvv6vhBWMAAAAAAAC4ZU2ePFk1atTQhg0b9Pjjj+uxxx7Tzp07JUlr166VJC1ZskSHDx/W/PnzJUkfffSRRo8erRdeeEHbt2/XhAkTNGrUKM2ePdth3c8884wGDRqk7du3KyoqSpL0008/6dChQ/r55581ZcoUjRkzRq1atVK+fPm0Zs0a9evXT48++qgOHDgg6VKP3KioKAUEBGjFihVatWqV/P391bx5cyUlJVl1mDVrlj744AOtXLlSJ0+e1IIFC65a7+TkZI0fP16bNm3Sl19+qX379ql3796SpLCwMH3xxReSpJ07d+rw4cNW8nPixImaM2eO3nrrLW3dulVDhgzR/fffr+XLl2d7nz/55JOaPHmy1q1bp+DgYEVHRys5OVmStGfPHjVv3lwdOnTQ5s2b9emnn2rlypUaMGCAJCk2NlYDBw7Uc889p507d2rRokW69957JUnTp09XnTp19PDDD+vw4cM6fPiwwsLCsizPpEmT9Mwzz2jx4sVq3LixTp8+rUaNGikyMlKxsbFatGiR/vrrL3Xu3NlhudmzZ8vLy0urVq3SW2+9JUlyc3PTjBkztHXrVs2ePVs//fSTnnrqKWuZ/v376+LFi/r555+1ZcsWvfTSS1Yi93qgZy0AAMAt5FboHSjRQxAAANw8LVu2tHrEPv3005o6daqWLVumcuXKKTg4WJJUoEABFSpUyFpmzJgxmjx5stq3by/pUg/cbdu26e2331avXr2s+QYPHmzNY5c/f37NmDFDbm5uKleunCZNmqSEhAQ9++yzkqQRI0boxRdf1MqVK9W1a1d9+umnSktL03vvvSebzSZJmjlzpoKCghQTE6NmzZpp2rRpGjFihLWtt956Sz/88MNV6/3gg5efC0uVKqUZM2aoZs2aOnfunPz9/a1hE0JCQqwxay9evKgJEyZoyZIlqlOnjrXsypUr9fbbb6t+/frZ2udjxoxR06ZNJV1KeBYrVkwLFixQ586dNXHiRPXo0cN68VfZsmU1Y8YM1a9fX2+++abi4+OVJ08etWrVSgEBASpRooTV8zlv3rzy8vKSn5+fw/G6mqefflpz587V8uXLdccdd0iSXnvtNUVGRmrChAnWfB988IHCwsK0a9cuRUREWGWbNGmSw/rSv7AsPDxczz//vPr166c33nhDkhQfH68OHTqoUqVK1v67nkjWAgBwi7svekxuFyF7yvLYAQAAgOuvcuXK1v/bbDYVKlRIR48ezXT+8+fPa8+ePerbt68efvhhK56SkqK8efM6zFujRo0My99xxx1yc7v8Y/XQ0FCHIQDc3d1VoEABqwybNm3SH3/8oYCAAIf1XLhwQXv27NGZM2d0+PBh1a5d25rm4eGhGjVqZBgKIb3169dr7Nix2rRpk06dOqW0tDRJl5KJFStWdLrMH3/8oYSEBCvRapeUlGQlTLPDnuiVLiWvy5Urp+3bt1v13bx5sz766CNrHmOM0tLSFBcXp6ZNm6pEiRIqVaqUmjdvrubNm6tdu3by8/PL9vbtJk+erPPnzys2NtYhabpp0yYtW7bMaY/XPXv2WMna6tWrZ5i+ZMkSTZw4UTt27NDZs2eVkpKiCxcuKCEhQX5+fho4cKAee+wxLV68WE2aNFGHDh0czsF/ik9NAAAAAAAAuGVd+dIvm81mJS6dOXfunCTp3XffdUiQSpcSrenZx1jNantXK8O5c+dUvXp1h+Slnb3nb06dP39eUVFRioqK0kcffaTg4GDFx8crKirKGlrBGXvdFy5cqKJFizpM8/b2vqayONvGo48+qoEDB2aYVrx4cXl5eem3335TTEyMFi9erNGjR2vs2LFat26d1QM4u+rVq6eFCxfqs88+0zPPPONQhujoaL300ksZlilcuLD1/1ce33379qlVq1Z67LHH9MILLyh//vxauXKl+vbtq6SkJPn5+emhhx5SVFSUFi5cqMWLF2vixImaPHmynnjiiRyVPTMkawEAAAAAAPCv5OXlJenSC7zsQkNDVaRIEe3du1c9evS44WWoVq2aPv30U4WEhCgwMNDpPIULF9aaNWussVtTUlK0fv16VatWzen8O3bs0IkTJ/Tiiy9aY7rGxsY6zOOs7hUrVpS3t7fi4+OzPeSBM7/++quKFy8uSTp16pR27dqlChUqWPXdtm2bypQpk+nyHh4eatKkiZo0aaIxY8YoKChIP/30k9q3by8vLy+HMl9NrVq1NGDAADVv3lweHh4aPny4VYYvvvhC4eHh8vDIfvpz/fr1SktL0+TJk63e05999lmG+cLCwtSvXz/169dPI0aM0LvvvnvdkrW8YAwAAAAAAAD/SiEhIfL19bVeMHXmzBlJ0rhx4zRx4kTNmDFDu3bt0pYtWzRz5kxNmTLlupehR48eKliwoNq0aaMVK1YoLi5OMTExGjhwoPUSskGDBunFF1/Ul19+qR07dujxxx/X6dOnM12nvYfqq6++qr179+rrr7/W+PHjHeYpUaKEbDabvv32Wx07dkznzp1TQECAhg8friFDhmj27Nnas2ePfvvtN7366qsZXq52Nc8995yWLl2q33//Xb1791bBggXVtm1bSZfGkF29erUGDBigjRs3avfu3frqq6+sF4x9++23mjFjhjZu3Kj9+/drzpw5SktLU7ly5SRdGid2zZo12rdvn44fP271UC5fvrzTl67dfffd+u677zRu3DhNmzZN0qWXgJ08eVLdunXTunXrtGfPHv3www/q06fPVRPBZcqUUXJysrVf586da714zG7w4MH64YcfFBcXp99++03Lli2zEtXXA8laAAAAAAAA/Ct5eHhoxowZevvtt1WkSBG1adNGkvTQQw/pvffe08yZM1WpUiXVr19fs2bNUsmSJa97Gfz8/PTzzz+rePHiat++vSpUqKC+ffvqwoULVk/bYcOG6YEHHlCvXr1Up04dBQQEqF27dpmuMzg4WLNmzdLnn3+uihUr6sUXX9Qrr7ziME/RokU1btw4PfPMMwoNDbWSpePHj9eoUaM0ceJEVahQQc2bN9fChQtzVPcXX3xRgwYNUvXq1XXkyBF98803Vk/eypUra/ny5dq1a5fq1aunyMhIjR49WkWKFJEkBQUFaf78+WrUqJEqVKigt956S//973+tl4MNHz5c7u7uqlixojW8gyTt3LnTSrZf6Z577tHChQs1cuRIvfrqqypSpIhWrVql1NRUNWvWTJUqVdLgwYMVFBTkMN7wlapUqaIpU6bopZde0p133qmPPvpIEydOdJgnNTVV/fv3t/ZdRESE9fKx68FmrjZS8W3g7Nmzyps3r86cOZNpV3QgK7fCm7l5K/ftpcZbo3K7CNkSXfFgbhchS7dC27lVXjB2/BZ4wdiaKa7fdm6Fe450a7Qd3F5uhbZzq7SbW+G+cyvcc1IjMh9T0pXcjs9rt0ue4MKFC4qLi1PJkiXl4+OT28UB/tVy0t7oWQsAAAAAAAAALoBkLQAAAAAAAAD169dP/v7+Tv/169cvt4t3W3D934YAAAAAAAAAuOGee+45DR8+3Om0f/OwIK6EZC0AAAAAAAAAhYSEKCQkJLeLcVtjGAQAAAAAAAAAcAEkawEAAAAAAADABZCsBQAAAAAAAAAXQLIWAAAAAAAAAFwAyVoAAAAAAAAAcAEkawEAAAAAAID/27dvn2w2mzZu3ChJiomJkc1m0+nTpyVJs2bNUlBQ0HXbXnh4uKZNm3bd1netxo4dq6pVq+Z2MW57HrldAAAAAAAAALiOcT8/eFO3N+beD27q9rISFhamw4cPq2DBgrldlOti1qxZGjx4sJVshmsjWQsAAAAAAAD8n7u7uwoVKpTbxbjlpaamymazyc2NH/bnBHsLAAAAAAAAt4R33nlHRYoUUVpamkO8TZs2evDBB7Vnzx61adNGoaGh8vf3V82aNbVkyRKHecPDwzVhwgQ9+OCDCggIUPHixfXOO+9Y068cBiEr2dlmVv7++29169ZNefLkUdGiRfX66687TD99+rQeeughBQcHKzAwUI0aNdKmTZus6Zs2bVLDhg0VEBCgwMBAVa9eXbGxsYqJiVGfPn105swZ2Ww22Ww2jR07Ntv1KlWqlAYMGCBjjC5evKjhw4eraNGiypMnj2rXrq2YmBhrfvvwEF9//bUqVqwob29vxcfHa926dWratKkKFiyovHnzqn79+vrtt9+s5YwxGjt2rIoXLy5vb28VKVJEAwcOzNH++zehZy0AAABuS/dFj8ntImRp4TfjcrsIAAC4lE6dOumJJ57QsmXL1LhxY0nSyZMntWjRIn333Xc6d+6cWrZsqRdeeEHe3t6aM2eOoqOjtXPnThUvXtxaz+TJkzV+/Hg9++yzmjdvnh577DHVr19f5cqVy3GZsrvNq3n55Zf17LPPaty4cfrhhx80aNAgRUREqGnTpla9fX199f333ytv3rx6++231bhxY+3atUv58+dXjx49FBkZqTfffFPu7u7auHGjPD09dffdd2vatGkaPXq0du7cKUny9/fPsjybN29WVFSU+vbtq+eff16SNGDAAG3btk2ffPKJihQpogULFqh58+basmWLypYtK0lKSEjQSy+9pPfee08FChRQSEiI9u7dq169eunVV1+VMUaTJ09Wy5YttXv3bgUEBOiLL77Q1KlT9cknn+iOO+7QkSNHHBLRtxuStQAAAAAAALgl5MuXTy1atNDHH39sJWvnzZunggULqmHDhnJzc1OVKlWs+cePH68FCxbo66+/1oABA6x4y5Yt9fjjj0uSnn76aU2dOlXLli27pmRtlSpVsrXNq6lbt66eeeYZSVJERIRWrVqlqVOnqmnTplq5cqXWrl2ro0ePytvbW5L0yiuv6Msvv9S8efP0yCOPKD4+Xk8++aTKly8vSVbyVJLy5s0rm82W7aEdVq9erVatWuk///mPhg0bJkmKj4/XzJkzFR8fryJFikiShg8frkWLFmnmzJmaMGGCJCk5OVlvvPGGw/5o1KiRw/rfeecdBQUFafny5WrVqpXi4+NVqFAhNWnSRJ6enipevLhq1aqVrbL+G5GsvUHoqQEAAAAAAHD99ejRQw8//LDeeOMNeXt766OPPlLXrl3l5uamc+fOaezYsVq4cKEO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AACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAuwCO3CwAAAADAudpDx+d2EbJlzZRRuV0EAACAfwV61gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI1gIAAAAAAACACyBZCwAAAAAAAAAugGQtAAAAAAAAALgAkrUAAAAAAAAA4AJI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vz7PPPNMkmTgwIHZa6+98vnPfz7V1dVtMkgAAAAAgPe6Vs+snTNnTnbeeeccfvjhufnmm/PGG2/kjTfeyC233JLDDjssH/7whzN37ty2HCsAAAAAwHtWq8PaE044IXfffXf+53/+J7Nnz84999yTe+65J7Nmzco555yTadOm5YQTTmjLsQIAAAAAvGe1Oqy9+uqrc/TRR+foo49Ohw4dGusdOnTIUUcdlaOOOiq//e1v22SQAAAAAADvda0Oa19++eVsvvnmLd4+ZMiQvPLKK63dPAAAAADA+0qrw9pNNtkk11xzTYu3X3PNNRk8eHBrNw8AAAAA8L7S6rD26KOPzs0335w999wzN998c55++uk8/fTTuemmm/LJT34yt9xyS8aPH9+WYwUAAAAAeM+qae2KRx99dGbNmpXvf//7uemmm5rc1qFDh5x00kk56qij3vYAAQAAAADeD1od1ibJySefnPHjx+fWW2/NM888kyQZOHBgRo8end69e7fJAAEAAAAA3g/eVlibJL17984BBxzQFmMBAAAAAHjfanVYe+utt+ZPf/pTvve97zV7+wknnJDddtstu+66a6sHxztrh4mntPcQVs1m7T0AAAAAAHjntfoLxk455ZQ899xzLd4+Y8aMnHrqqa3dPAAAAADA+0qrw9oHHnggO+ywQ4u3b7fddrn//vtbu3kAAAAAgPeVVl8GYfHixamtrV3p7QsXLmzt5gFK611xCRGXDwEAAIB3nVbPrN1qq61y9dVXN3tbURT53e9+ly222KLVAwMAAAAAeD9pdVh7zDHHZOrUqdl3333zwAMPpK6uLnV1dbn//vuz77775o477sgxxxzTlmMFAAAAAHjPavVlEA4++OA88cQTOeWUU/K73/0uVVVLct+GhoZUKpWceOKJGTduXJsNFAAAAADgvazVYW2STJo0KQcffHCuvvrqPPnkk0mSwYMHZ+zYsRk8eHCbDBAAAAAA4P2g1ZdBWGrw4MH52te+lgkTJmT99dfPE088keuvvz5z585ti/EBAAAAALwvrNbM2nPOOSdnn312/v73v6d3796N9euuuy777LNP3njjjRRFkSQ5++yzc+eddzZZDgAAAACA5q3WzNprrrkmgwcPbhLA1tXV5Ygjjkh1dXUuvvjiPPDAA/n+97+fZ555JqeddlqbDxgAAAAA4L1otcLaf/3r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q0vVT2+8sbjpsVFWv2/e8X5avOR31dwxU5n6qX7RG82+9pepn15fUNvk2GjpvSbl6afm+qalY6b27Ke6usVvfa6R9u2n+sV1q3Su0Z791FLfJM0fS7VXPy2eX5e3OtdorKd9+um1115r9bl7smI/zZ07d8m9LrcMwJpSqrB2TZg8eXK+853vrFDfaKON2mE0vFfc3d4DWAWT84v2HgKsQO/A6ns39E2SfD//295DgCbube8BrAJ9QxlNb+8BrILv57J3ZLvz5s1Lz54935FtA7SkVGFt7969U11dnRdffLFJ/cUXX0y/fv2aXadfv36rtfzxxx+fiRMnNv7c0NCQV155Jeuuu24qlUqz69B+5s6dmwEDBuS5555Ljx492ns48K6gb6B19A60jt6B1advyq0oisybNy/9+/dv76EA70OlCms7duyYESNGZMqUKRk7dmySJWHqlClTMn78+GbX2WmnnTJlypT8f//f/9dYu+WWW7LTTjs1u3ynTp3SqVOnJrW11167LYbPO6hHjx4OYmA16RtoHb0DraN3YPXpm/IyoxZoL6UKa5Nk4sSJGTduXEaOHJntt98+Z555ZhYsWJDDDjssSXLIIYdkgw02yOTJk5Mk//3f/51Ro0bljDPOyCc/+clcccUVmTZtWn72s5+1524AAAAAAKyW0oW1+++/f2bPnp2TTjopM2fOzDbbbJMbb7yx8UvEnn322VRVLbug+Ic+9KFcfvnlOfHEE/Otb30rm266aX7/+99nq622aq9dAAAAAABYbaULa5Nk/PjxLV724Pbbb1+htu+++2bfffd9h0dFe+jUqVMmTZq0wqUrgJbpG2gdvQOto3dg9ekbAFpSKYqiaO9BAAAAAAC831W99SIAAAAAALzThLUAAAAAACUgrAV4D6pUKvn973/f5ssCzVu+j55++ulUKpVMnz69XccEAAC8+whrWS133HFHqqur88lPfrK9hwLvGoceemgqlUoqlUo6duyYTTbZJN/97ndTV1f3jt3nv//97+yxxx5tviyU0fI91qFDh2y00Ub5xje+kddff729hwbtYvmeWP6/xx9/PH/5y1/yqU99Kv3791+tD+vuu+++fPrTn06fPn3SuXPnDBo0KPvvv39mzZr1zu4MvMu0dL50++23p1Kp5LXXXlthnUGDBuXMM89sUrvtttuy5557Zt11103Xrl2zxRZb5Ktf/WpmzJjxDo4egDIQ1rJaLrroohxzzDH5y1/+khdeeKHdxlFbW9tu9w2tsfvuu+ff//53HnvssXz1q1/NySefnB/84AcrLNdWz+1+/fqt8rcLr86yUFZLe+zJJ5/Mj3/845x//vmZNGlSew8L2s3Snlj+v4022igLFizI8OHD85Of/GSVtzV79uzstttu6dWrV2666aY8/PDDueSSS9K/f/8sWLDgHduHN9544x3bNrxT2uJ86fzzz8/o0aPTr1+//Pa3v82//vWvnHfeeZkzZ07OOOOMNh4xAGUjrGWVzZ8/P1deeWWOOuqofPKTn8yll17a5PZrr7022223XTp37pzevXtn7733brxt8eLFOe644zJgwIB06tQpm2yySS666KIkyaWXXpq11167ybZ+//vfp1KpNP588sknZ5tttsmFF16YjTbaKJ07d06S3Hjjjfnwhz+ctddeO+uuu2722muvPPHEE0229fzzz+fAAw9Mr169stZaa2XkyJH5xz/+kaeffjpVVVWZNm1ak+XPPPPMDBw4MA0NDW/3VwaNOnXqlH79+mXgwIE56qijMnr06FxzzTU59NBDM3bs2Jx22mnp379/Nt988yTJc889l/322y9rr712evXqlc985jN5+umnm2zz4osvzpZbbplOnTpl/fXXz/jx4xtvW362VG1tbcaPH5/1118/nTt3zsCBAzN58uRml02SBx54ILvuumu6dOmSddddN1/60pcyf/78xtuXjvmHP/xh1l9//ay77rr5r//6LyfVtKulPTZgwICMHTs2o0ePzi233JIkaWhoyOTJk7PRRhulS5cuGT58eH7zm980Wf+hhx7KXnvtlR49eqR79+75yEc+0vh+8s9//jMf//jH07t37/Ts2TOjRo3KPffcs8b3EVbH0p5Y/r/q6ursscceOfXUU5scp72VqVOnZs6cObnwwguz7bbbZqONNsouu+ySH//4x9loo40al1tZHzU0NOS73/1uNtxww3Tq1CnbbLNNbrzxxsZ1l14+5Morr8yoUaPSuXPnXHbZZUmSCy+8MEOHDk3nzp0zZMiQ/PSnP22j3xK0rbc6X1oVzz//fCZMmJAJEybk4osvzsc+9rEMGjQoH/3oR3PhhRfmpJNOavuBA1AqwlpW2a9//esMGTIkm2++eQ4++OBcfPHFKYoiSXL99ddn7733zp577pl77703U6ZMyfbbb9+47iGHHJJf/epXOfvss/Pwww/n/PPPT7du3Vbr/h9//PH89re/ze9+97vG6wAuWLAgEydOzLRp0zJlypRUVVVl7733bgxa58+fn1GjRmXGjBm55pprct999+Ub3/hGGhoaMmjQoIwePTqXXHJJk/u55JJLcuihh6aqSnvwzunSpUvjLNopU6bk0UcfzS233JLrrrsub7zxRsaMGZPu3bvnr3/9a6ZOnZpu3bpl9913b1zn3HPPzX/913/lS1/6Uh544IFcc8012WSTTZq9r7PPPjvXXHNNfv3rX+fRRx/NZZddlkGDBjW77IIFCzJmzJiss846+ec//5mrrroqt956a5MgOFnyp3lPPPFEbrvttvz85z/PpZde2qoTEngnPPjgg/n73/+ejh07JkkmT56cX/ziFznvvPPy0EMP5dhjj83BBx+cP//5z0mSGTNm5KMf/Wg6deqUP/3pT7n77rtz+OGHN16qZN68eRk3blz+9re/5c4778ymm26aPffcM/PmzWu3fYQ1qV+/fqmrq8vVV1/deOz3Zm/VR2eddVbOOOOM/PCHP8z999+fMWPG5NOf/nQee+yxJtv55je/mf/+7//Oww8/nDFjxuSyyy7LSSedlNNOOy0PP/xwvve97+Xb3/52fv7zn7/j+w2ra2XnS6vqqquuSm1tbb7xjW80e/ubJ7kA8B5UwCr60Ic+VJx55plFURTFG2+8UfTu3bu47bbbiqIoip122qn4/Oc/3+x6jz76aJGkuOWWW5q9/ZJLLil69uzZpHb11VcXyz89J02aVHTo0KGYNWvWSsc4e/bsIknxwAMPFEVRFOeff37RvXv34uWXX252+SuvvLJYZ511itdff70oiqK4++67i0qlUjz11FMrvR9YHePGjSs+85nPFEVRFA0NDcUtt9xSdOrUqfja175WjBs3rujbt2+xePHixuV/+ctfFptvvnnR0NDQWFu8eHHRpUuX4qabbiqKoij69+9fnHDCCS3eZ5Li6quvLoqiKI455phi1113bbK9lpb92c9+VqyzzjrF/PnzG2+//vrri6qqqmLmzJmN+zNw4MCirq6ucZl999232H///Vf9lwJtaNy4cUV1dXWx1lprFZ06dSqSFFVVVcVvfvOb4vXXXy+6du1a/P3vf2+yzhFHHFEceOCBRVEUxfHHH19stNFGRW1t7SrdX319fdG9e/fi2muvbawt30dPPfVUkaS4995722T/YHUt3xNL/9tnn31WWG755+1b+da3vlXU1NQUvXr1Knbffffi9NNPb3xfKIq37qP+/fsXp512WpPadtttVxx99NFFUSzrm6XHmksNHjy4uPzyy5vUTjnllGKnnXZapXHDmrSy86XbbrutSFK8+uqrK6w3cODA4sc//nFRFEVx1FFHFT169FhDIwagjEwdZJU8+uijueuuu3LggQcmSWpqarL//vs3Xspg+vTp2W233Zpdd/r06amurs6oUaPe1hgGDhyY9dZbr0ntsccey4EHHpiNN944PXr0aJwt+Oyzzzbe97bbbptevXo1u82xY8emuro6V199dZIll2TYZZddWpx1CK113XXXpVu3buncuXP22GOP7L///jn55JOTJMOGDWucAZgs+RKXxx9/PN27d0+3bt3SrVu39OrVK6+//nqeeOKJzJo1Ky+88EKLPfdmhx56aKZPn57NN988EyZMyM0339zisg8//HCGDx+etdZaq7G28847p6GhIY8++mhjbcstt0x1dXXjz+uvv74vmaFd7bLLLpk+fXr+8Y9/ZNy4cTnssMPyuc99Lo8//ngWLlyYj3/844391K1bt/ziF79o/PPs6dOn5yMf+Ug6dOjQ7LZffPHFHHnkkdl0003Ts2fP9OjRI/Pnz298r4EyWtoTS/87++yzV2m9733ve016Zenz/LTTTsvMmTNz3nnnZcstt8x5552XIUOG5IEHHkiy8j6aO3duXnjhhey8885N6jvvvHMefvjhJrWRI0c2/nvBggV54okncsQRRzQZ06mnnrrCZa+gvb3V+dKqKoqiyeXgAHj/qWnvAfDucNFFF6Wuri79+/dvrBVFkU6dOuWcc85Jly5dWlx3ZbclSVVV1Qp/HtTctS+XD4+W+tSnPpWBAwfmggsuSP/+/dPQ0JCtttqq8U/F3+q+O3bsmEMOOSSXXHJJPvvZz+byyy/PWWedtdJ1oDV22WWXnHvuuenYsWP69++fmpplL79vfm7Pnz8/I0aMaLxW3/LWW2+91b5Exwc/+ME89dRT+eMf/5hbb701++23X0aPHr3CNTtXx5tPxiuVius8067WWmutxkuBXHzxxRk+fHguuuiibLXVVkmWXK5ngw02aLLO0i/We6v3inHjxuXll1/OWWedlYEDB6ZTp07ZaaedfNklpbZ8T6yOr3zlK9lvv/0af17+2G/dddfNvvvum3333Tff+973su222+aHP/xhfv7zn79lH63OuJdaer30Cy64IDvssEOT5Zb/wBDK4K3Ol3r06JEkmTNnzgqXMnjttdfSs2fPJMlmm22WOXPm5N///nfWX3/9NTZ+AMrDzFreUl1dXX7xi1/kjDPOaDJD47777kv//v3zq1/9KltvvXWmTJnS7PrDhg1LQ0ND47UB32y99dbLvHnzmnyb8NJr0q7Myy+/nEcffTQnnnhidttttwwdOjSvvvpqk2W23nrrTJ8+Pa+88kqL2/niF7+YW2+9NT/96U9TV1eXz372s29537C6lp40f+ADH2gS1Dbngx/8YB577LH06dMnm2yySZP/evbsme7du2fQoEEt9lxzevTokf333z8XXHBBrrzyyvz2t79tti+GDh2a++67r0k/Tp06NVVVVY1ffgZlV1VVlW9961s58cQTs8UWW6RTp0559tlnV+inAQMGJFnyXvHXv/61xS/Jmzp1aiZMmJA999yz8Uv9XnrppTW5S7DG9OrVq0mftPSe1bFjxwwePLjx/WJlfdSjR4/0798/U6dObVKfOnVqtthiixbH0rdv3/Tv3z9PPvnkCv27/BebQXtblfOlTTfdNFVVVbn77rubrPvkk09mzpw52WyzzZIk++yzTzp27JjTTz+92ft67bXX3undAaCdmVnLW7ruuuvy6quv5ogjjmj8xHepz33uc7nooovygx/8ILvttlsGDx6cAw44IHV1dbnhhhty3HHHZdCgQRk3blwOP/zwnH322Rk+fHieeeaZzJo1K/vtt1922GGHdO3aNd/61rcyYcKE/OMf/1ilLypaZ511su666+ZnP/tZ1l9//Tz77LP55je/2WSZAw88MN/73vcyduzYTJ48Oeuvv37uvffe9O/fPzvttFOSJeHUjjvumOOOOy6HH354m80Mgdb6/Oc/nx/84Af5zGc+0/jN2c8880x+97vf5Rvf+EY23HDDnHzyyfnKV76SPn36ZI899si8efMyderUHHPMMSts70c/+lHWX3/9bLvttqmqqspVV12Vfv36NfsFFZ///OczadKkjBs3LieffHJmz56dY445Jl/4whfSt2/fNbD30Db23XfffP3rX8/555+fr33tazn22GPT0NCQD3/4w5kzZ06mTp2aHj16ZNy4cRk/fnz+53/+JwcccECOP/749OzZM3feeWe23377bL755tl0003zy1/+MiNHjszcuXPz9a9/3XsF71rz58/P448/3vjzU089lenTp6dXr175wAc+0Ow61113Xa644ooccMAB2WyzzVIURa699trccMMNjV/U+lZ99PWvfz2TJk3K4MGDs8022+SSSy7J9OnTm/0rkuV95zvfyYQJE9KzZ8/svvvuWbx4caZNm5ZXX301EydObLtfDLwNq3K+9JWvfCVf/OIX89WvfjU1NTUZNmxYnnvuuRx33HHZcccd86EPfShJMmDAgPz4xz/O+PHjM3fu3BxyyCEZNGhQnn/++fziF79It27dcsYZZ7THbgKwhphZy1u66KKLMnr06BUOPJIlBx/Tpk1Lr169ctVVV+Waa67JNttsk1133TV33XVX43Lnnntu9tlnnxx99NEZMmRIjjzyyMaZGL169cr//u//5oYbbsiwYcPyq1/9qvFanitTVVWVK664InfffXe22mqrHHvssfnBD37QZJmOHTvm5ptvTp8+fbLnnntm2LBh+f73v7/Cn84dccQRqa2tzeGHH96K3xC0ra5du+Yvf/lLPvCBD+Szn/1shg4dmiOOOCKvv/5645/QjRs3LmeeeWZ++tOfZsstt8xee+21wjdqL9W9e/ecfvrpGTlyZLbbbrs8/fTTueGGG5q9nELXrl1z00035ZVXXsl2222XffbZJ7vttlvOOeecd3Sfoa3V1NRk/PjxOf3003P88cfn29/+diZPnpyhQ4dm9913z/XXX984M2/dddfNn/70p8yfPz+jRo3KiBEjcsEFFzRe7uOiiy7Kq6++mg9+8IP5whe+kAkTJqRPnz7tuXvQatOmTcu2226bbbfdNkkyceLEbLvttjnppJNaXGeLLbZI165d89WvfjXbbLNNdtxxx/z617/OhRdemC984QtJ3rqPJkyYkIkTJ+arX/1qhg0blhtvvDHXXHNNNt1005WO94tf/GIuvPDCXHLJJRk2bFhGjRqVSy+91MxaSmVVzpfuv//+nHXWWRk3blyOO+64bLnlljn00EOz9dZb59prr21yndqjjz46N998c2bMmJG99947Q4YMyRe/+MX06NEjX/va19bkrgHQDirFmy8WCu9Dp5xySq666qrcf//97T0UAAAAAN6nzKzlfW3+/Pl58MEHc8455zT75+MAAAAAsKYIa3lfGz9+fEaMGJGPfexjLoEAAAAAQLtyGQQAAAAAgBIwsxYAAAAAoASEtQAAAAAAJSCsBQAAAAAoAWEtAAAAAEAJCGsBAAAAAEpAWAsAsIouvfTSVCqVPP300+09FAAA4D1IWAsAlNLSYLRSqeRvf/vbCrcXRZEBAwakUqlkr732Wu3t//SnP82ll17aBiMFAABoG8JaAKDUOnfunMsvv3yF+p///Oc8//zz6dSpU6u225qw9gtf+EIWLVqUgQMHtuo+AQAAVkZYCwCU2p577pmrrroqdXV1TeqXX355RowYkX79+r3jY1iwYEGSpLq6Op07d06lUnnH7xMAAHj/EdYCAKV24IEH5uWXX84tt9zSWKutrc1vfvObHHTQQSss39DQkDPPPDNbbrllOnfunL59++bLX/5yXn311cZlBg0alIceeih//vOfGy+18LGPfSzJsssv/PnPf87RRx+dPn36ZMMNN2xy25uvWfvHP/4xo0aNSvfu3dOjR49st912TWYDP/bYY/nc5z6Xfv36pXPnztlwww1zwAEHZM6cOW34mwIAAN7tatp7AAAAKzNo0KDstNNO+dWvfpU99tgjyZJwdM6cOTnggANy9tlnN1n+y1/+ci699NIcdthhmTBhQp566qmcc845uffeezN16tR06NAhZ555Zo455ph069YtJ5xwQpKkb9++TbZz9NFHZ7311stJJ53UOLO2OZdeemkOP/zwbLnlljn++OOz9tpr5957782NN96Ygw46KLW1tRkzZkwWL16cY445Jv369cuMGTNy3XXX5bXXXkvPnj3b+DcGAAC8WwlrAYDSO+igg3L88cdn0aJF6dKlSy677LKMGjUq/fv3b7Lc3/72t1x44YW57LLLmsy63WWXXbL77rvnqquuykEHHZSxY8fmxBNPTO/evXPwwQc3e5+9evXKlClTUl1d3eK45syZkwkTJmT77bfP7bffns6dOzfeVhRFkuRf//pXnnrqqVx11VXZZ599Gm8/6aSTWvW7AAAA3rtcBgEAKL399tsvixYtynXXXZd58+bluuuua/YSCFdddVV69uyZj3/843nppZca/xsxYkS6deuW2267bZXv88gjj1xpUJskt9xyS+bNm5dvfvObTYLaJI3XtV06c/amm27KwoULV/n+AQCA9x8zawGA0ltvvfUyevToXH755Vm4cGHq6+ubzFJd6rHHHsucOXPSp0+fZrcza9asVb7PjTba6C2XeeKJJ5IkW2211Uq3M3HixPzoRz/KZZddlo985CP59Kc/nYMPPtglEAAAgCaEtQDAu8JBBx2UI488MjNnzswee+yRtddee4VlGhoa0qdPn1x22WXNbmO99dZb5fvr0qVLa4e6gjPOOCOHHnpo/vCHP+Tmm2/OhAkTMnny5Nx5552NX14GAAAgrAUA3hX23nvvfPnLX86dd96ZK6+8stllBg8enFtvvTU777zzW4atSy9T8HYMHjw4SfLggw9mk002Wemyw4YNy7Bhw3LiiSfm73//e3beeeecd955OfXUU9/2OAAAgPcG16wFAN4VunXrlnPPPTcnn3xyPvWpTzW7zH777Zf6+vqccsopK9xWV1eX1157rfHntdZaq8nPrfGJT3wi3bt3z+TJk/P66683uW3pF4zNnTs3dXV1TW4bNmxYqqqqsnjx4rd1/wAAwHuLmbUAwLvGuHHjVnr7qFGj8uUvfzmTJ0/O9OnT84lPfCIdOnTIY489lquuuipnnXVW47VuR4wYkXPPPTennnpqNtlkk/Tp0ye77rrrao2nR48e+fGPf5wvfvGL2W677XLQQQdlnXXWyX333ZeFCxfm5z//ef70pz9l/Pjx2XfffbPZZpulrq4uv/zlL1NdXZ3Pfe5zrf5dAAAA7z3CWgDgPeW8887LiBEjcv755+db3/pWampqMmjQoBx88MHZeeedG5c76aST8swzz+T000/PvHnzMmrUqNUOa5PkiCOOSJ8+ffL9738/p5xySjp06JAhQ4bk2GOPTZIMHz48Y8aMybXXXpsZM2aka9euGT58eP74xz9mxx13bLP9BgAA3v0qxdK/0QMAAAAAoN24Zi0AAAAAQAkIawEAAAAASkBYCwAAAABQAsJaAAAAAIASENYCAAAAAJSAsBYAAAAAoASEtQAAAAAAJSCsBQAAAAAoAWEtAAAAAEAJCGsBAAAAAEpAWAsAAAAAUALCWgAAAACAEhDWAgAAAACUwP8PAVikGkbQ/9UAAAAASUVORK5CYII=\n"
          },
          "metadata": {}
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "5ee68fe7"
      },
      "source": [
        "### 5. Create CLAHE Preprocessed Evaluation Dataset\n",
        "To fairly evaluate the models trained with CLAHE preprocessing (`densenet121`, `resnet50`, and `intermediate`), we need to apply CLAHE to the external validation set. We will save the processed images to a temporary directory."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "89f0214e",
        "outputId": "48f964c0-63a2-41e3-bea5-e40e83aa40d9"
      },
      "source": [
        "import cv2\n",
        "import shutil\n",
        "\n",
        "def apply_clahe_to_dir(src_dir, dest_dir):\n",
        "    if os.path.exists(dest_dir):\n",
        "        shutil.rmtree(dest_dir)\n",
        "    os.makedirs(dest_dir)\n",
        "\n",
        "    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))\n",
        "\n",
        "    for root, dirs, files in os.walk(src_dir):\n",
        "        for file in files:\n",
        "            if file.lower().endswith(('.png', '.jpg', '.jpeg')):\n",
        "                # Get relative path to maintain subfolder (class) structure\n",
        "                rel_path = os.path.relpath(root, src_dir)\n",
        "                target_subdir = os.path.join(dest_dir, rel_path)\n",
        "                os.makedirs(target_subdir, exist_ok=True)\n",
        "\n",
        "                # Read image in grayscale to apply CLAHE\n",
        "                img_path = os.path.join(root, file)\n",
        "                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)\n",
        "\n",
        "                # Apply CLAHE\n",
        "                cl_img = clahe.apply(img)\n",
        "\n",
        "                # Save the processed image\n",
        "                cv2.imwrite(os.path.join(target_subdir, file), cl_img)\n",
        "\n",
        "# Source and temporary destination directories\n",
        "fast_evaluation_dir = os.path.join(path, 'val')\n",
        "clahe_evaluation_dir = '/tmp/val_clahe'\n",
        "\n",
        "print(\"Applying CLAHE to validation dataset...\")\n",
        "apply_clahe_to_dir(fast_evaluation_dir, clahe_evaluation_dir)\n",
        "print(\"Finished creating CLAHE preprocessed dataset.\")"
      ],
      "execution_count": 6,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Applying CLAHE to validation dataset...\n",
            "Finished creating CLAHE preprocessed dataset.\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "c5bad095"
      },
      "source": [
        "### 6. Run Fair Evaluation - 1700 images\n",
        "Now we will evaluate each model using its matching dataset:\n",
        "* **Vanilla model** -> Evaluated on the **Raw** validation dataset.\n",
        "* **CLAHE models** (densenet121, resnet50, intermediate) -> Evaluated on the **CLAHE** validation dataset."
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 473
        },
        "id": "9e65043e",
        "outputId": "2e38b9b6-ea1b-4f16-e513-c3ecc27581ed"
      },
      "source": [
        "fair_results = []\n",
        "\n",
        "# Configuration defining which dataset to use for each model\n",
        "model_configs = {\n",
        "    'densenet121_best.keras': {'dir': clahe_evaluation_dir, 'is_custom': False},\n",
        "    'resnet50_best.keras': {'dir': clahe_evaluation_dir, 'is_custom': False},\n",
        "    'intermediate_best.keras': {'dir': clahe_evaluation_dir, 'is_custom': True},\n",
        "    'vanilla_best.keras': {'dir': fast_evaluation_dir, 'is_custom': True}\n",
        "}\n",
        "\n",
        "for name, model in loaded_models.items():\n",
        "    config = model_configs.get(name)\n",
        "    if not config:\n",
        "        continue\n",
        "\n",
        "    print(f\"\\nEvaluating {name} on matching preprocessed directory: {config['dir']}...\")\n",
        "\n",
        "    # Automatically detect size and color channels\n",
        "    input_shape = model.input_shape\n",
        "    height, width = input_shape[1], input_shape[2]\n",
        "    channels = input_shape[3] if len(input_shape) > 3 else 3\n",
        "    color_mode = 'grayscale' if channels == 1 else 'rgb'\n",
        "\n",
        "    # Generate evaluation data from the correct directory\n",
        "    model_test_generator = test_datagen.flow_from_directory(                config['dir'],\n",
        "        target_size=(height, width),\n",
        "        color_mode=color_mode,\n",
        "        batch_size=BATCH_SIZE,\n",
        "        class_mode='binary',        shuffle=False\n",
        "    )\n",
        "\n",
        "    model_test_generator.reset()\n",
        "    y_true_dir = model_test_generator.classes\n",
        "\n",
        "    # Predict\n",
        "    y_pred_prob = model.predict(model_test_generator, verbose=1)\n",
        "    if y_pred_prob.shape[1] == 1:\n",
        "        y_pred = (y_pred_prob > 0.5).astype(int).flatten()\n",
        "        y_pred_prob_pos = y_pred_prob.flatten()\n",
        "    else:\n",
        "        y_pred = np.argmax(y_pred_prob, axis=1)\n",
        "        y_pred_prob_pos = y_pred_prob[:, 1]\n",
        "\n",
        "    # Handle custom class mapping\n",
        "    if config['is_custom']:\n",
        "        y_true_final = 1 - y_true_dir\n",
        "    else:\n",
        "        y_true_final = y_true_dir\n",
        "\n",
        "    # Metrics\n",
        "    acc = accuracy_score(y_true_final, y_pred)\n",
        "    prec = precision_score(y_true_final, y_pred, average='binary', zero_division=0)\n",
        "    rec = recall_score(y_true_final, y_pred, average='binary', zero_division=0)\n",
        "    f1 = f1_score(y_true_final, y_pred, average='binary', zero_division=0)\n",
        "    try:\n",
        "        auc = roc_auc_score(y_true_final, y_pred_prob_pos)\n",
        "    except:\n",
        "        auc = np.nan\n",
        "\n",
        "    fair_results.append({\n",
        "        'Model': name,\n",
        "        'Accuracy': acc,\n",
        "        'Precision': prec,\n",
        "        'Recall': rec,\n",
        "        'F1-Score': f1,\n",
        "        'AUC': auc\n",
        "    })\n",
        "\n",
        "df_fair_results = pd.DataFrame(fair_results)\n",
        "display(df_fair_results)"
      ],
      "execution_count": 7,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "\n",
            "Evaluating densenet121_best.keras on matching preprocessed directory: /tmp/val_clahe...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m334s\u001b[0m 6s/step\n",
            "\n",
            "Evaluating intermediate_best.keras on matching preprocessed directory: /tmp/val_clahe...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m40s\u001b[0m 734ms/step\n",
            "\n",
            "Evaluating resnet50_best.keras on matching preprocessed directory: /tmp/val_clahe...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m315s\u001b[0m 6s/step\n",
            "\n",
            "Evaluating vanilla_best.keras on matching preprocessed directory: /root/.cache/kagglehub/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset/versions/1/val...\n",
            "Found 1700 images belonging to 2 classes.\n",
            "\u001b[1m54/54\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m43s\u001b[0m 784ms/step\n"
          ]
        },
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "                     Model  Accuracy  Precision    Recall  F1-Score       AUC\n",
              "0   densenet121_best.keras  0.912353   0.958170  0.862353  0.907740  0.971996\n",
              "1  intermediate_best.keras  0.870588   0.801724  0.984706  0.883844  0.971857\n",
              "2      resnet50_best.keras  0.935882   0.969582  0.900000  0.933496  0.984125\n",
              "3       vanilla_best.keras  0.949412   0.953682  0.944706  0.949173  0.987787"
            ],
            "text/html": [
              "\n",
              "  <div id=\"df-ed9e74d2-bd13-4648-95be-d6e9a5e09c85\" class=\"colab-df-container\">\n",
              "    <div>\n",
              "<style scoped>\n",
              "    .dataframe tbody tr th:only-of-type {\n",
              "        vertical-align: middle;\n",
              "    }\n",
              "\n",
              "    .dataframe tbody tr th {\n",
              "        vertical-align: top;\n",
              "    }\n",
              "\n",
              "    .dataframe thead th {\n",
              "        text-align: right;\n",
              "    }\n",
              "</style>\n",
              "<table border=\"1\" class=\"dataframe\">\n",
              "  <thead>\n",
              "    <tr style=\"text-align: right;\">\n",
              "      <th></th>\n",
              "      <th>Model</th>\n",
              "      <th>Accuracy</th>\n",
              "      <th>Precision</th>\n",
              "      <th>Recall</th>\n",
              "      <th>F1-Score</th>\n",
              "      <th>AUC</th>\n",
              "    </tr>\n",
              "  </thead>\n",
              "  <tbody>\n",
              "    <tr>\n",
              "      <th>0</th>\n",
              "      <td>densenet121_best.keras</td>\n",
              "      <td>0.912353</td>\n",
              "      <td>0.958170</td>\n",
              "      <td>0.862353</td>\n",
              "      <td>0.907740</td>\n",
              "      <td>0.971996</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>1</th>\n",
              "      <td>intermediate_best.keras</td>\n",
              "      <td>0.870588</td>\n",
              "      <td>0.801724</td>\n",
              "      <td>0.984706</td>\n",
              "      <td>0.883844</td>\n",
              "      <td>0.971857</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>2</th>\n",
              "      <td>resnet50_best.keras</td>\n",
              "      <td>0.935882</td>\n",
              "      <td>0.969582</td>\n",
              "      <td>0.900000</td>\n",
              "      <td>0.933496</td>\n",
              "      <td>0.984125</td>\n",
              "    </tr>\n",
              "    <tr>\n",
              "      <th>3</th>\n",
              "      <td>vanilla_best.keras</td>\n",
              "      <td>0.949412</td>\n",
              "      <td>0.953682</td>\n",
              "      <td>0.944706</td>\n",
              "      <td>0.949173</td>\n",
              "      <td>0.987787</td>\n",
              "    </tr>\n",
              "  </tbody>\n",
              "</table>\n",
              "</div>\n",
              "    <div class=\"colab-df-buttons\">\n",
              "\n",
              "  <div class=\"colab-df-container\">\n",
              "    <button class=\"colab-df-convert\" onclick=\"convertToInteractive('df-ed9e74d2-bd13-4648-95be-d6e9a5e09c85')\"\n",
              "            title=\"Convert this dataframe to an interactive table.\"\n",
              "            style=\"display:none;\">\n",
              "\n",
              "  <svg xmlns=\"http://www.w3.org/2000/svg\" height=\"24px\" viewBox=\"0 -960 960 960\">\n",
              "    <path d=\"M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z\"/>\n",
              "  </svg>\n",
              "    </button>\n",
              "\n",
              "  <style>\n",
              "    .colab-df-container {\n",
              "      display:flex;\n",
              "      gap: 12px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert {\n",
              "      background-color: #E8F0FE;\n",
              "      border: none;\n",
              "      border-radius: 50%;\n",
              "      cursor: pointer;\n",
              "      display: none;\n",
              "      fill: #1967D2;\n",
              "      height: 32px;\n",
              "      padding: 0 0 0 0;\n",
              "      width: 32px;\n",
              "    }\n",
              "\n",
              "    .colab-df-convert:hover {\n",
              "      background-color: #E2EBFA;\n",
              "      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);\n",
              "      fill: #174EA6;\n",
              "    }\n",
              "\n",
              "    .colab-df-buttons div {\n",
              "      margin-bottom: 4px;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert {\n",
              "      background-color: #3B4455;\n",
              "      fill: #D2E3FC;\n",
              "    }\n",
              "\n",
              "    [theme=dark] .colab-df-convert:hover {\n",
              "      background-color: #434B5C;\n",
              "      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);\n",
              "      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));\n",
              "      fill: #FFFFFF;\n",
              "    }\n",
              "  </style>\n",
              "\n",
              "    <script>\n",
              "      const buttonEl =\n",
              "        document.querySelector('#df-ed9e74d2-bd13-4648-95be-d6e9a5e09c85 button.colab-df-convert');\n",
              "      buttonEl.style.display =\n",
              "        google.colab.kernel.accessAllowed ? 'block' : 'none';\n",
              "\n",
              "      async function convertToInteractive(key) {\n",
              "        const element = document.querySelector('#df-ed9e74d2-bd13-4648-95be-d6e9a5e09c85');\n",
              "        const dataTable =\n",
              "          await google.colab.kernel.invokeFunction('convertToInteractive',\n",
              "                                                    [key], {});\n",
              "        if (!dataTable) return;\n",
              "\n",
              "        const docLinkHtml = 'Like what you see? Visit the ' +\n",
              "          '<a target=\"_blank\" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'\n",
              "          + ' to learn more about interactive tables.';\n",
              "        element.innerHTML = '';\n",
              "        dataTable['output_type'] = 'display_data';\n",
              "        await google.colab.output.renderOutput(dataTable, element);\n",
              "        const docLink = document.createElement('div');\n",
              "        docLink.innerHTML = docLinkHtml;\n",
              "        element.appendChild(docLink);\n",
              "      }\n",
              "    </script>\n",
              "  </div>\n",
              "\n",
              "\n",
              "  <div id=\"id_dc5190fc-0c8a-4db2-8ca5-1a12a47345d9\">\n",
              "    <style>\n",
              "      .colab-df-generate {\n",
              "        background-color: #E8F0FE;\n",
              "        border: none;\n",
              "        border-radius: 50%;\n",
              "        cursor: pointer;\n",
              "        display: none;\n",
              "        fill: #1967D2;\n",
              "        height: 32px;\n",
              "        padding: 0 0 0 0;\n",
              "        width: 32px;\n",
              "      }\n",
              "\n",
              "      .colab-df-generate:hover {\n",
              "        background-color: #E2EBFA;\n",
              "        box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);\n",
              "        fill: #174EA6;\n",
              "      }\n",
              "\n",
              "      [theme=dark] .colab-df-generate {\n",
              "        background-color: #3B4455;\n",
              "        fill: #D2E3FC;\n",
              "      }\n",
              "\n",
              "      [theme=dark] .colab-df-generate:hover {\n",
              "        background-color: #434B5C;\n",
              "        box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);\n",
              "        filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));\n",
              "        fill: #FFFFFF;\n",
              "      }\n",
              "    </style>\n",
              "    <button class=\"colab-df-generate\" onclick=\"generateWithVariable('df_fair_results')\"\n",
              "            title=\"Generate code using this dataframe.\"\n",
              "            style=\"display:none;\">\n",
              "\n",
              "  <svg xmlns=\"http://www.w3.org/2000/svg\" height=\"24px\"viewBox=\"0 0 24 24\"\n",
              "       width=\"24px\">\n",
              "    <path d=\"M7,19H8.4L18.45,9,17,7.55,7,17.6ZM5,21V16.75L18.45,3.32a2,2,0,0,1,2.83,0l1.4,1.43a1.91,1.91,0,0,1,.58,1.4,1.91,1.91,0,0,1-.58,1.4L9.25,21ZM18.45,9,17,7.55Zm-12,3A5.31,5.31,0,0,0,4.9,8.1,5.31,5.31,0,0,0,1,6.5,5.31,5.31,0,0,0,4.9,4.9,5.31,5.31,0,0,0,6.5,1,5.31,5.31,0,0,0,8.1,4.9,5.31,5.31,0,0,0,12,6.5,5.46,5.46,0,0,0,6.5,12Z\"/>\n",
              "  </svg>\n",
              "    </button>\n",
              "    <script>\n",
              "      (() => {\n",
              "      const buttonEl =\n",
              "        document.querySelector('#id_dc5190fc-0c8a-4db2-8ca5-1a12a47345d9 button.colab-df-generate');\n",
              "      buttonEl.style.display =\n",
              "        google.colab.kernel.accessAllowed ? 'block' : 'none';\n",
              "\n",
              "      buttonEl.onclick = () => {\n",
              "        google.colab.notebook.generateWithVariable('df_fair_results');\n",
              "      }\n",
              "      })();\n",
              "    </script>\n",
              "  </div>\n",
              "\n",
              "    </div>\n",
              "  </div>\n"
            ],
            "application/vnd.google.colaboratory.intrinsic+json": {
              "type": "dataframe",
              "variable_name": "df_fair_results",
              "summary": "{\n  \"name\": \"df_fair_results\",\n  \"rows\": 4,\n  \"fields\": [\n    {\n      \"column\": \"Model\",\n      \"properties\": {\n        \"dtype\": \"string\",\n        \"num_unique_values\": 4,\n        \"samples\": [\n          \"intermediate_best.keras\",\n          \"vanilla_best.keras\",\n          \"densenet121_best.keras\"\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Accuracy\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0.03455767624295032,\n        \"min\": 0.8705882352941177,\n        \"max\": 0.9494117647058824,\n        \"num_unique_values\": 4,\n        \"samples\": [\n          0.8705882352941177,\n          0.9494117647058824,\n          0.9123529411764706\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Precision\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0.07965851785072393,\n        \"min\": 0.8017241379310345,\n        \"max\": 0.9695817490494296,\n        \"num_unique_values\": 4,\n        \"samples\": [\n          0.8017241379310345,\n          0.9536817102137767,\n          0.9581699346405229\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"Recall\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0.05318462543752325,\n        \"min\": 0.8623529411764705,\n        \"max\": 0.9847058823529412,\n        \"num_unique_values\": 4,\n        \"samples\": [\n          0.9847058823529412,\n          0.9447058823529412,\n          0.8623529411764705\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"F1-Score\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0.028766351782003242,\n        \"min\": 0.883843717001056,\n        \"max\": 0.9491725768321513,\n        \"num_unique_values\": 4,\n        \"samples\": [\n          0.883843717001056,\n          0.9491725768321513,\n          0.9077399380804954\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    },\n    {\n      \"column\": \"AUC\",\n      \"properties\": {\n        \"dtype\": \"number\",\n        \"std\": 0.008236715064525292,\n        \"min\": 0.9718574394463667,\n        \"max\": 0.9877868512110726,\n        \"num_unique_values\": 4,\n        \"samples\": [\n          0.9718574394463667,\n          0.9877868512110726,\n          0.971995847750865\n        ],\n        \"semantic_type\": \"\",\n        \"description\": \"\"\n      }\n    }\n  ]\n}"
            }
          },
          "metadata": {}
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "747c1beb"
      },
      "source": [
        "### 7. Visualize Fair Model Comparison"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/",
          "height": 636
        },
        "id": "1fcde2e1",
        "outputId": "94321930-9bba-4d89-c5b7-a09909af262e"
      },
      "source": [
        "# Reorder and plot the comparison using matching pipeline configurations\n",
        "order_map = {\n",
        "    'densenet121_best.keras': 0,\n",
        "    'resnet50_best.keras': 1,\n",
        "    'intermediate_best.keras': 2,\n",
        "    'vanilla_best.keras': 3\n",
        "}\n",
        "\n",
        "df_fair_sorted = df_fair_results.copy()\n",
        "df_fair_sorted['order'] = df_fair_sorted['Model'].map(order_map)\n",
        "df_fair_sorted = df_fair_sorted.sort_values('order').drop(columns=['order'])\n",
        "\n",
        "df_fair_melted = df_fair_sorted.melt(id_vars='Model', var_name='Metric', value_name='Value')\n",
        "\n",
        "plt.figure(figsize=(14, 7))\n",
        "sns.barplot(x='Metric', y='Value', hue='Model', data=df_fair_melted, palette='viridis')\n",
        "plt.title('Fair Comparison: CLAHE Models on CLAHE Data vs Vanilla Model on Raw Data', fontsize=16)\n",
        "plt.xlabel('Metrics', fontsize=12)\n",
        "plt.ylabel('Score', fontsize=12)\n",
        "plt.ylim(0, 1.05)\n",
        "plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')\n",
        "plt.grid(axis='y', linestyle='--', alpha=0.7)\n",
        "plt.tight_layout()\n",
        "plt.show()"
      ],
      "execution_count": 9,
      "outputs": [
        {
          "output_type": "display_data",
          "data": {
            "text/plain": [
              "<Figure size 1400x700 with 1 Axes>"
            ],
            "image/png": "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idcffvhB586dS3a+RYsW6fz588qbN69at259t6pnyZ49u8qVK6cCBQrc9W2nR69evSQl33vW+bnlnA/2kytXLr3//vuSrv8C5tdff83kGt0+QUFBGjZsmBYsWCCHw6F58+bdtSGWAAD/TiRrYQsLFizQ008/rfvvv185cuSQn5+fihcvrl69emnfvn1ul0luzNrE44GdP39eAwcOVMmSJeXr65vq+IKSdPjwYasXzPjx45UzZ84U58+XL5/Kli2bpHzu3Llq0qSJcubMKV9fXxUtWlS9evXS/v373a4n8RhxP/30kxo1aqTs2bMrR44cat26tcsYYHPmzFHdunWVNWtWBQUFqX379jp06FCSdTrH4GrUqJGio6P1+uuvq1SpUvLz81PBggXVu3dvnThxwm19VqxYoRdeeEFVqlRR7ty55evrq8KFC6tz587J9mpJfEzCw8PVu3dvBQcHy9vb2+o5ltL4bwcOHFCvXr1UvHhx+fr6KjAwUEWLFtUjjzyiadOmud3msmXL1Lp1a+XNm1c+Pj4qWLCgOnfurM2bN7udP/G4otu3b1f79u2t9lWoUEHjxo27rT/jvV3nU0ZcvnxZ8+bNk3Q9seBMLsyZM0dXr169LdvIDL169VJ8fLxmzJiRZJrzQT8tD/TpjVFJOnbsmHr16qUCBQrIz89PpUuX1htvvKErV66kur358+erRYsWypMnj3x8fFSoUCH95z//0Z9//pnqsolFRERowIABKlOmjPz8/BQQEKDg4GA1adJEH3zwQbrWJUl79+5Vz549VbRoUfn6+ipnzpxq0qSJvvnmG7fzJ47zM2fOqF+/fgoODpaPj4+Cg4P1wgsv6MKFC+mqw5w5c3T48GH5+Pjos88+k4dHyrcnNWvWvG09tlavXq0DBw4oV65cateunXr27Cnp3v5SIyU+Pj6aPHmypOvX3O+++85l+tGjR/Xuu++qcePGKlKkiHx9fRUUFKT69evr888/V0JCgsv8zvPB6eZxH53jnl67dk1ff/21unbtqnLlyilbtmzy9/dX2bJl9eKLL6Z7LNe6devK4XBo7ty5yc7z8ccfy+FwqF27dlZZQkKCvvjiC9WrV09BQUHy9vZW3rx5VblyZb3wwgtpHqe1bt26qlChgmJjY1NM2jivSd26dbPGWc3IPY9zXObp06crLCxMTz31lPLnzy9fX1+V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1tjmN0vpc2XZsmUZvg4VKVJETZo0UWRkpBYsWKCvv/5acXFxat++fZrHTg8ODtaoUaMkpT1+EitWrJiaNGmihIQETZ8+PcVxVu12z5NWt3JupFeRIkWscaPr1Kmj2rVrp7qM83q2dOlSa2zQxLZt26bt27fLw8NDDz74oFXuvLY7v7y52cyZM92Wt2zZUtKNBN2dZKdrdWqcv/CQpOHDh7tMu5VrgDP5Onv2bP3xxx9Wb1vp+lju2bJl088//3zHx6tdsmSJNQTUq6++6jIto7HtHJc8I9dOY4zmzJmTtsoDAO4pJGuR6ZzjyX3yyScuD+gRERHq1q1bsjcvd9JHH32kUqVKKSwsTPXr19e6deuSzBMbG6upU6eqatWq2rNnj1U+aNAgSdLo0aNdxq80xuitt97S9u3bFRQUpGeeeebONySRV155xWVc2piYGPXr10+XL19WrVq1VK9ePWua85h88cUX1gsMpOu9N7p3757kJUq3w6effuo2SXnq1Clt3rxZkuuN6iuvvCJJ+uyzz6yelU7Tp0/X999/L29vbw0YMOC21bFcuXIqV66cNm7cmK7lbuV8Sq/p06crPj5etWrVSvISv8TKly+vGjVqKDY29rY+ZN9tjz/+uM6ePauzZ8+qRo0aaVomIzHaoEEDVatWTVFRUerXr59iYmKsaceOHbPWebN8+fLphRde0OXLl9WmTRu3P7GOiYnR999/n6YX2M2cOVNbtmxJUn7p0iXrJTRp/cntM888o2zZsmnr1q0aM2aMy08ot23bprfeekvS9fGk7zRvb29988038vPz08KFC9W2bVuFhYUlme/8+fMaPny46tWr53IM0suZfP3Pf/4jT0/PZOd74okn5OPjYyV67nXr169XgwYNtG7dOgUGBmr27NkuP5F2XvtXrlxpfaHj9MUXX2jevHnJrtv56wznCyhv5lz3Rx995FK+b98+tz+ZTg9nUnTatGkpDoGwbds2zZs3z22i3/mFZkZ/su78smjSpEn69ddf5eXlpW7duiWZz473PGlxK+dGRixYsEBnz55N9dchTvXr11ft2rV15coVPfvss4qOjramnT17Vs8++6yk6zHt/MWDJL3wwgvy9PTUN998k2Qs1blz5+q7775zu70+ffpYL7kcMmSI9YK1xE6dOqUvv/wyTfVPiZ2u1WkxZswYeXh4aPXq1S73Z7dyDXAmXz/++GMZY6whEKTrX+A3bNhQ27dv1/r16+Xv7+9yT3s7XLhwQW+//bbat28vY4y6dOlifRHvlNHYTuu1c/78+dbLxKTrY+SOGDFCGzZsyHjDAAC2xTAIyHSvv/66li5dqi+//FKrVq1StWrVFBkZqdWrV6tEiRJq165dqi8juN1y5Mih9evXq3PnzgoNDVWDBg1UvHhxVapUSQEBAfrrr7+0ceNGRUVFKVu2bC4vc3j22We1YcMGzZo1SzVq1FDDhg2VN29ebd26Vfv27ZO/v7/mzJljvXjqbqhbt64SEhJUtmxZNW7cWAEBAVq3bp1OnjypvHnzJuk5MnDgQM2cOVM//vijSpQooTp16ujatWtavXq1AgIC1KtXL7c/g7wVX3zxhfr166fixYvr/vvvV7Zs2XTmzBmtXbtWV65cUePGjV16gLVs2VLDhg3TW2+9pWbNmqlevXoqUqSI9u7dq61bt8rT01OTJ092+7PGjHImkxM/BKbFrZxPThEREapTp06y26hWrZo++eQTK1GR3FujE+vWrZs2b96sr776SgMHDkxXm9Ji3bp1Kb44qUiRInrzzTdv+3ZTk9EYnTVrlho1aqS5c+dqzZo1ql+/vqKjo/XLL7+oUqVKyp07t9vEwjvvvKOIiAjNmTNHVapUUeXKlVWiRAl5eXnp+PHj2r59uy5fvqyffvopxQS7dD2B0b17dxUsWFBVqlRRjhw59Pfff2v9+vW6ePGi7r///jR/EZQvXz7Nnj1bnTp10htvvKFZs2apatWqOn36tFavXq24uDj17Nnzrn2xVLNmTa1Zs0adOnXSDz/8oMWLF6tq1aoqUaKEPDw8dPToUW3evFnx8fEqUaKEfH19k6xjyZIlKcbJ008/rSZNmuiXX36RlHqc5MiRQ61bt9aCBQv01VdfJUky3A5TpkyxEu3uPPzww0legJaa7777zvr59rVr13T+/Hlt375dp06dknT957vTp0+3fkbsVLVqVT322GNatGiRqlatqkaNGilnzpzavn279u3bp9dff11vv/2222126NBBH3zwgZo2barGjRtbL7589913lStXLoWEhKhjx44aPny4vvnmG9133306ffq09VPpggULZjjp0LZtW+XIkcNKDBUrVszty4WOHj1qjX9arVo1BQcHKy4uTrt27dK+ffvk4+Oj9957L0N1aNeunXLmzGn1DmzdurXb4TzseM+TFrdybtwtc+bMUePGjbVo0SIVL15cDz74oK5du6ZVq1YpMjJS1apV08cff+yyTJUqVTR27Fi9+uqrat++vWrXrq2SJUvqwIED2rRpk1566SVNmDAhybayZMmiJUuWqHXr1nrvvff0xRdfqFKlSipcuLCio6O1f/9+7dmzR3nz5r3la6jdrtWpue+++/Sf//xHM2fOVEhIiDUe+61cAxo2bChvb2/rZWiJk7XS9WTuDz/8oNjYWDVr1szt50NaOe9bjDGKiopSeHi4duzYoWvXrsnb21sjRozQsGHDkrw0NKOx3bx5c2XJkkXfffed6tevr9KlS8vT01P16tVTz5491aZNG1WvXl1btmxRmTJl1LBhQ2XJkkW///67Tp48qSFDhrgdHgEAcI8zwB1StGhRI8lMmzYt1Xl37txpHn30UVOgQAHj5+dnSpcubV599VUTGRlpunfv7nY9ISEhRpIJCQlxKZ82bZqRZLp3735b2vHTTz+Zbt26mVKlSpnAwEDj7e1t8ufPb5o1a2YmTpxozp0753a5OXPmmEaNGpmgoCDj7e1tgoODTY8ePczevXvdzu/cX2FhYW6nSzLJhWxYWJiRZIoWLepSvmrVKiPJNGzY0ERFRZnBgweb4sWLGx8fH5MvXz7To0cPEx4enuw6u3btaooUKWJ8fX1N0aJFTd++fc2pU6eS3ffJlaelrosXLzbPPfecqVq1qsmTJ4/x8fExhQsXNo0aNTIzZswwsbGxbtf3008/mVatWplcuXIZLy8vkz9/ftOpUyfz+++/u52/YcOGRpJZtWqV2+kptcF5DJJbNi3Sez45z+fU/ho2bGhWrlxpJBkfH59kz8vEzpw5Y7y9vY0ka385z5nUPh6cx9HdOeuM2dT+KleunOb95jwuvXv3TvMyzmM9a9Yst9PTG6PGGHP06FHTo0cPky9fPuPj42NKlChhhgwZYi5fvpzqufXjjz+a9u3bm0KFChlvb28TFBRkypcvb5544gkzZ84cc/nyZZf53R2HNWvWmIEDB5patWqZ/PnzGx8fH5M/f35Tt25d89FHH5moqKg07x+nP//803Tv3t0ULlzYqtdDDz1k5s6d63b+1OI88XUnI2JiYsyUKVNMmzZtTKFChYyvr6/x8/MzxYsXNx07djT//e9/k1wP0nrOhYSEmOHDhxtJpkaNGmmqz3fffWckmRw5cpgrV6647IPU2uiM35uvd8bcuOan9jdgwIA01dOYG+d84j9/f3/rHOnfv79ZuXKlSUhISHYdsbGx5v333zcVK1Y0AQEBJmfOnObhhx82y5cvT/b6bYwxV65cMa+++qopVaqU8fHxcXt9WLNmjWnSpInJnTu3CQgIMPfff795++23TUxMTKrxk5rnn3/e5Ti7ExERYd555x3TqlUrU7x4cRMQEGCyZctmKlSoYPr165di7KfFCy+8YNXh+++/T3a+jNzzJFfulNy9T3LlKR3L5O5HMnpupMS5rbVr16Zpfud2PD093U4/d+6cGTp0qClfvrzx8/MzAQEBpmrVquadd94x0dHRya530aJFpn79+iZLliwmMDDQPPDAA2b+/PmptisyMtK89957pm7dutZnSYECBUzNmjXN4MGDzYYNG1zmv5V7VDtcq1P67E/syJEjxtfX10gyS5cutcpv5RrQoEEDI8mULl06ybTdu3db9Xr33XfT3B6nxPc+zj9PT08TFBRkSpUqZdq3b28mTJhgTp8+neJ6MhLbzv3StGlTkyNHDuPh4ZHkHLl06ZJ5/fXXTdmyZY2fn5/Jmzevadu2rdm8efMtf+YCAOzJYQyvjgT+qUJDQ/XQQw+pYcOGKfbcAgAAAAAAQOZjzFoAAAAAAAAAsAGStQAAAAAAAABgAyRrAQAAAAAAAMAGGLMWAAAAAAAAAGyAnrUAAAAAAAAAYAMkawEAAAAAAADABrwyuwKZLSEhQSdPnlTWrFnlcDgyuzoAAAAAACATGWN06dIlFSxYUB4e9HEDcHf965O1J0+eVHBwcGZXAwAAAAAA2MixY8dUuHDhzK4GgH+Zf32yNmvWrJKuX4SzZcuWybUBAAAAAACZKTIyUsHBwVa+AADupn99stY59EG2bNlI1gIAAAAAAEliqEQAmYLBVwAAAAAAAADABkjWAgAAAAAAAIANkKwFAAAAAAAAABv4149ZCwAAAAAA8G8WHx+va9euZXY1gH8sHx8feXikrc8syVoAAAAAAIB/IWOMTp06pQsXLmR2VYB/NA8PDxUvXlw+Pj6pzkuyFgAAAAAA4F/ImajNmzevAgIC5HA4MrtKwD9OQkKCTp48qYiICBUpUiTVOCNZCwAAAAAA8C8THx9vJWpz5cqV2dUB/tHy5MmjkydPKi4uTt7e3inOywvGAAAAAAAA/mWcY9QGBARkck2Afz7n8Afx8fGpzkuyFgAAAAAA4F+KoQ+AOy89cUayFgAAAAAAAABsgGQtAAAAAAAA7nmNGjXSwIEDM7sa/xp22d/Tp09XUFBQZlfjtuEFYwAAAAAAALA80ibkrm5vyQ+j7ur27iWNGjVSlSpVNHHiRJfyF198UevXr9cff/yh8uXLa/v27S7TQ0NDNWHCBG3cuFGRkZEqXbq0Bg8erK5du1rz7N69WyNGjNCWLVt09OhRTZgwwRbJV6fQ0FA99NBD+vvvv/9RydjU0LMWAAAAAAAAuMf06tVLnTt3djttw4YNqlSpkr799lvt3LlTPXv2VLdu3bR48WJrnujoaJUoUULvvPOO8ufPf7eqbXvGGMXFxWXa9knWAgAAAAAA4J5y+fJldevWTYGBgSpQoIDGjRvnMj0mJkaDBg1SoUKFlCVLFtWuXVuhoaHWdOdP55ctW6by5csrMDBQLVq0UEREhDVPaGioatWqpSxZsigoKEj16tXT0aNHremLFi1StWrV5OfnpxIlSmjUqFEuST6Hw6EpU6aoXbt2CggIUOnSpfX999+71POPP/5Qy5YtFRgYqHz58umpp57S2bNnJUk9evTQ6tWr9eGHH8rhcMjhcOjIkSOSpEmTJqlfv34qUaKE2/3z+uuva/To0XrggQdUsmRJDRgwQC1atNCCBQuseWrWrKn3339fTzzxhHx9fdN3AP5fXFyc+vfvr+zZsyt37twaPny4jDHW9NSOw9GjR9WmTRvlyJFDWbJk0X333acff/xRR44c0UMPPSRJypEjhxwOh3r06JGmOp05c0Y1atRQu3btFBMTo4SEBI0dO1bFixeXv7+/KleurPnz51vzh4aGyuFw6KefflL16tXl6+urdevW6dChQ3rssceUL18+BQYGqmbNmlqxYoXLtj799FOVLl1afn5+ypcvnzp27Jih/ZgYyVoAAAAAAADcUwYPHqzVq1dr0aJFWr58uUJDQ7V161Zrev/+/fXrr79q7ty52rlzpzp16qQWLVrowIED1jzR0dH64IMPNGvWLK1Zs0bh4eEaNGiQpOtJyLZt26phw4bauXOnfv31V/Xp00cOh0OStHbtWnXr1k0DBgzQn3/+qc8//1zTp0/X22+/7VLPUaNG6fHHH9fOnTvVqlUrde3aVefPn5ckXbhwQY0bN1bVqlW1efNmLV26VH/99Zcef/xxSdKHH36ounXr6plnnlFERIQiIiIUHByc4X128eJF5cyZM8PLuzNjxgx5eXlp48aN+vDDDzV+/HhNmTLFmp7acejXr59iYmK0Zs0a7dq1S++++64CAwMVHBysb7/9VpK0b98+RURE6MMPP0y1PseOHVODBg10//33a/78+fL19dXYsWM1c+ZMTZ48Wbt379ZLL72k//znP1q9erXLsq+99preeecd7dmzR5UqVVJUVJRatWqllStXatu2bWrRooXatGmj8PBwSdLmzZv14osv6s0339S+ffu0dOlSPfjgg7e8TxmzFgAAAAAAAPeMqKgoffXVV/r666/VpEkTSdeThoULF5YkhYeHa9q0aQoPD1fBggUlSYMGDdLSpUs1bdo0jRkzRpJ07do1TZ48WSVLlpR0PbH45ptvSpIiIyN18eJFtW7d2ppevnx5qw6jRo3Sa6+9pu7du0uSSpQoodGjR+vVV19VSMiNMX979OihJ598UpI0ZswYTZo0SRs3blSLFi308ccfq2rVqlZ9JGnq1KkKDg7W/v37VaZMGfn4+CggIOCWhyn45ptvtGnTJn3++ee3tJ6bBQcHa8KECXI4HCpbtqx27dqlCRMm6JlnnknTcQgPD1eHDh1UsWJFSXLpKexMLOfNmzdNY9bu27dPzZo1U7t27TRx4kQ5HA7FxMRozJgxWrFiherWrWttY926dfr888/VsGFDa/k333xTzZo1c9l+5cqVrX+PHj1aCxcu1Pfff6/+/fsrPDxcWbJkUevWrZU1a1YVLVpUVatWzfjO/H8kawEAAAAAAHDPOHTokGJjY1W7dm2rLGfOnCpbtqwkadeuXYqPj1eZMmVclouJiVGuXLmsfwcEBFiJWEkqUKCATp8+ba2vR48eat68uZo1a6amTZvq8ccfV4ECBSRJO3bs0Pr161160sbHx+vq1auKjo5WQECAJKlSpUrW9CxZsihbtmzWNnbs2KFVq1YpMDDQbRtvrn9GrVq1Sj179tSXX36p++6777as06lOnTpWb2NJqlu3rsaNG6f4+Pg0HYcXX3xRzz33nJYvX66mTZuqQ4cOLvssra5cuaIGDRqoS5cuLi9jO3jwoKKjo12SsJIUGxubJLFao0YNl39HRUVp5MiRWrJkiSIiIhQXF6crV65Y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9dFHH2nu3Lk6efJkmvfJd999p9KlS8vPz0/NmzfXsWPHXKYvWrRI1apVk5+fn0qUKKFRo0YpLi5OkmSM0ciRI1WkSBH5+vqqYMGCevHFF619ffToUb300ktW29IqJCREBQoU0M6dOyVJ69atU4MGDeTv76/g4GC9+OKL1jGQrvfgHT16tLp166Zs2bKpT58+kqQhQ4aoTJkyCggIUIkSJTR8+HCXY7Njxw499NBDypo1q7Jly6bq1atr8+bNaa6n3dCzFgAA4P/VmGz/n+Bt7nt3f5YIAPeiu/0T7oz4J/zsG8hMM2bM0HPPPaf169frwoULaty4sZ5++mlNmDBBV65c0ZAhQ/T444/rl19+UUREhJ588km99957ateunS5duqS1a9e6vDdp1apVKlCggFatWqWDBw+qc+fOqlKlip555hlJUv/+/fXnn39q7ty5KliwoBYuXKgWLVpo165deuCBBzRx4kSNGDFC+/btkySXIQxCQ0OVN29e5ciRQ40bN9Zbb72lXLlySZJ+/fVXBQUFqUaNGtb8TZs2lYeHh37//Xe1a9cu1X0RHR2tt99+WzNnzpSPj4+ef/55PfHEE1q/fr0kae3aterWrZsmTZqkBg0a6NChQ1YiNCQkRN9++60mTJiguXPn6r777tOpU6e0Y8cOSdKCBQtUuXJl9enTx9oXqTHG6MUXX9TixYu1du1alSpVSocOHVKLFi301ltvaerUqTpz5oz69++v/v37u/Q6/uCDDzRixAiFhIRYZVmzZtX06dNVsGBB7dq1S88884yyZs2qV199VdL1nslVq1bVZ599Jk9PT23fvl3e3t5pqqsdkawFAAAAAADAPaV06dJ67733JElvvfWWqlatqjFjxljTp06dquDgYO3fv19RUVGKi4tT+/btVbRoUUlSxYoVXdaXI0cOffzxx/L09FS5cuX0yCOPaOXKlXrmmWcUHh6uadOmKTw8XAULFpQkDRo0SEuXLtW0adM0ZswYZc+eXQ6HQ/nz53dZb4sWLdS+fXsVL15chw4d0uuvv66WLVvq119/laenp06dOqW8efO6LOPl5aWcOXPq1KlTadoX165d08cff6zatWtLup7ILl++vDZu3KhatWpp1KhReu2119S9e3dJUokSJTR69Gi9+uqrCgkJUXh4uPLnz6+mTZvK29tbRYoUUa1atSRJOXPmlKenp7JmzZqkbe7ExcXpP//5j7Zt26Z169apUKFCkqSxY8eqa9eu1ri3pUuX1qRJk9SwYUN99tln8vPzkyQ1btxYr7zyiss6hw0bZv1/sWLFNGjQIM2dO9dK1oaHh2vw4MEqV66cte57GclaAAAAAAAA3FOqV69u/f+OHTu0atUqty/kOnTokB5++GE1adJEFStWVPPmzfXwww+rY8eOLsMR3HffffL09LT+XaBAAe3atUuStGvXLsXHx6tMmTIu646JibF6yCbniSeesP6/YsWKqlSpkkqWLKnQ0FA1adIkfY1OhpeXl2rWrGn9u1y5cgoKCtKePXtUq1Yt7dixQ+vXr9fbb79tzRMfH6+rV68qOjpanTp10sSJE1WiRAm1aNFCrVq1Ups2beTllf604UsvvSRfX1/99ttvyp07t1W+Y8cO7dy5U7Nnz7bKjDFKSEhQWFiYypcvL0kuPYyd5s2bp0mTJunQoUNW4j1btmzW9JdffllPP/20Zs2apaZNm6pTp04qWbJkuutuF4xZCwAAAAAAgHtKlixZrP+PiopSmzZttH37dpe/AwcO6MEHH5Snp6d+/vln/fTTT6pQoYI++ugjlS1bVmFhYdY6bv7ZvMPhUEJCgrV+T09PbdmyxWX9e/bs0YcffpiuepcoUUK5c+fWwYMHJUn58+fX6dOnXeaJi4vT+fPn09STNS2ioqI0atQol7rv2rVLBw4ckJ+fn4KDg7Vv3z59+umn8vf31/PPP68HH3zQZVzYtGrWrJlOnDihZcuWJanDs88+61KHHTt26MCBAy6J1cTHVbo+TETXrl3VqlUrLV68WNu2bdMbb7yh2NhYa56RI0dq9+7deuSRR/TLL7+oQoUKWrhwYbrrbhf0rAUAAAAAAMA9q1q1avr2229VrFixZHuDOhwO1atXT/Xq1dOIESNUtGhRLVy4UC+//HKq669atari4+N1+vRpNWjQwO08Pj4+io+PT3Vdx48f17lz51SgQAFJUt26dXXhwgVt2bLF6i38yy+/KCEhwRrWIDVxcXHavHmzNXTBvn37dOHCBau3arVq1bRv3z6VKlUq2XX4+/urTZs2atOmjfr166dy5cpp165dqlatWprbJkmPPvqo2rRpoy5dusjT09PqWVytWjX9+eefKdbBnQ0bNqho0aJ64403rLKjR48mma9MmTIqU6aMXnrpJT355JOaNm1amsb7tSN61gIAAAAAAOCe1a9fP50/f15PPvmkNm3apEOHDmnZsmXq2bOn4uPj9fvvv2vMmDHavHmzwsPDtWDBAp05c8ZKZqamTJky6tq1q7p166YFCxYoLCxMGzdu1NixY7VkyRJJ18dSjYqK0sqVK3X27FlFR0crKipKgwcP1m+//aYjR45o5cqVeuyxx1SqVCk1b95cklS+fHm1aNFCzzzzjDZu3Kj169erf//+euKJJ6zxcVPj7e2tF154Qb///ru2bNmiHj16qE6dOlbydsSIEZo5c6ZGjRql3bt3a8+ePZo7d641Fuz06dP11Vdf6Y8//tDhw4f19ddfy9/f3xrft1ixYlqzZo1OnDihs2fPSpJOnDihcuXKaePGjUnq065dO82aNUs9e/bU/PnzJUlDhgzRhg0b1L9/f6vX86JFi9S/f/8U21a6dGmFh4dr7ty5OnTokCZNmuTSa/bKlSvq37+/QkNDdfToUa1fv16bNm1K87G1I5K1AAAAAAAAuGcVLFhQ69evV3x8vB5++GFVrFhRAwcOVFBQkDw8PJQtWzatWbNGrVq1UpkyZTRs2DCNGzdOLVu2TPM2pk2bpm7duumVV15R2bJl1bZtW23atElFihSRJD3wwAPq27evOnfurDx58ui9996Tp6endu7cqUcffVRlypRR7969Vb16da1du1a+vr7WumfPnq1y5cqpSZMmatWqlerXr68vvvgizXULCAjQkCFD1KVLF9WrV0+BgYGaN2+eNb158+ZavHixli9frpo1a6pOnTqaMGGClYwNCgrSl19+qXr16qlSpUpasWKFfvjhB2s83jfffFNHjhxRyZIllSdPHknXX2q2b98+RUdHu61Tx44dNWPGDD311FNasGCBKlWqpNWrV2v//v1q0KCBqlatqhEjRqSakH700Uf10ksvqX///qpSpYo2bNig4cOHW9M9PT117tw5devWTWXKlNHjjz+uli1batSoUWnef3bjMMaYzK5EZoqMjFT27Nl18eJFl8GJAQDAv0+NycNTnymTbe47OrOrAOBf7pE2IZldhVSdLW3/Ef/iy8SmPpMNtKlwIrOrkKqQB6fe1vX9W/IEV69eVVhYmIoXLy4/P7/Mrg7wj5aeeLP/JxgA2Eztl+2fKPl9vP0TTgAAAAAAwBXDIAAAAAAAAAA21LJlSwUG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hx07dujgwYPKmjWry3quXr2qQ4cO6eLFi4qIiFDt2rWtaV5eXqpRo0aSoRAS27Jli0aOHKkdO3bo77//VkJCgqTrycQKFSq4XebgwYOKjo62Eq1OsbGxVsI0LZyJXul68rps2bLas2eP1d6dO3dq9uzZ1jzGGCUkJCgsLEzNmjVT0aJFVaJECbVo0UItWrRQu3btFBAQkObtO40bN06XL1/W5s2bXZKmO3bs0KpVq9z2eD106JCVrK1evXqS6StWrNDYsWO1d+9eRUZGKi4uTlevXlV0dLQCAgL04osv6rnnntPy5cvVtGlTdejQweUcvFUkawEAAAAAAHDPuvmlXw6Hw0pcuhMVFSVJ+vLLL10SpNL1RGtizjFWU9teSnWIiopS9erVXZKXTs6ev+l1+fJlNW/eXM2bN9fs2bOVJ08ehYeHq3nz5tbQCu44275kyRIVKlTIZZqvr2+G6uJuG88++6xefPHFJNOKFCkiHx8fbd26VaGhoVq+fLlGjBihkSNHatOmTVYP4LRq0KCBlixZom+++UavvfaaSx3atGmjd999N8kyBQoUsP7/5uN75MgRtW7dWs8995zefvtt5cyZU+vWrVPv3r0VGxurgIAAPf3002revLmWLFmi5cuXa+zYsRo3bpxeeOGFdNU9OSRrAQAAAAAA8I/k4+Mj6foLvJzy5cunggUL6vDhw+ratesdr0O1atU0b9485c2bV9myZXM7T4ECBfT7779bY7fGxcVpy5Ytqlatmtv59+7dq3Pnzumdd96xxnTdvHmzyzzu2l6hQgX5+voqPDw8zUMeuPPbb7+pSJEikqS///5b+/fvV/ny5a32/vnnnypVqlSyy3t5ealp06Zq2rSpQkJCFBQUpF9++UXt27eXj4+PS51TUqtWLfXv318tWrSQl5eXBg0aZNXh22+/VbFixeTllfb055YtW5SQkKBx48ZZvae/+eabJPMFBwerb9++6tu3r4YOHaovv/zytiVrecEYAAAAAAAA/pHy5s0rf39/6wVTFy9elCSNGjVKY8eO1aRJk7R//37t2rVL06ZN0/jx4297Hbp27arcuXPrscce09q1axUWFqbQ0FC9+OKL1kvIBgwYoHfeeUffffed9u7dq+eff14XLlxIdp3OHqofffSRDh8+rO+//16jR492mado0aJyOBxavHixzpw5o6ioKGXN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5BP973//04ABAyRJTZs2Vd26ddW2bVstX75cR44c0YYNG/TGG29o8+bNunLlivr376/Q0FAdPXpU69ev16ZNm6xkb7FixRQVFaWVK1fq7Nmzio6OliQNHTpU3bp1S1KXLFmyaMmSJfLy8lLLli0VFRWlMmXKqGvXrurWrZsWLFigsLAwbdy4UWPHjtWSJUtS3T+zZs3Snj179Pvvv6tr167y9/e3pk+fPl1fffWV/vjjDx0+fFhff/21/P39VbRo0XTtw38KetYCAIC7ovbLozO7Cqkrk9kVAAAAQFo0btxYOXPm1L59+9SlSxerfPz48erVq5ceeOAB5c6dW0OGDFFkZOQdrcvt2OYrr7yizZs3a9SoUcqWLZvGjx+v5s2bS7o+RMOPP/6oN954Qz179tSZM2eUP39+Pfjgg8qXL588PT117tw5devWTX/99Zdy586t9u3ba9SoUZKkBx54QH379lXnzp117tw5hYSEaOTIkYqIiEh2XN3AwED99NNPat68uR555BH9+OOPmjZtmt566y298sorOnHihHLnzq06deqodevWKbbtq6++Up8+fVStWjUFBwdrzJgxGjRokDU9KChI77zzjl5++WXFx8erYsWK+uGHH5QrV6507cN/CocxxmR2JTJTZGSksmfProsXL1rjcNwO98Lbhc/eI28X/n388MyuQqpGremV2VVIVciDUzO7CmlC7Nwe90LcSMTOv829kKyNL3N7xhW7k9pUOJHZVUiTeyF2+My5fe6Fzx0+c24fYuf2uBc+c6R743PndsfOncoT2M3Vq1cVFham4sWLy8/PL7OrA/yjpSfeGAYBAAAAAAAAAGyAZC0AAAAAAABwB6xdu1aBgYHJ/gE3s/9vQwAAAAAAAIB7UI0aNbR9+/bMrgbuISRrAQAAAAAAgDvA399fpUqVyuxq4B7CMAgAAAAAAAAAYAMkawEAAAAAAP6ljDGZXQXgHy89cUayFgAAAAAA4F/G29tbkhQdHZ3JNQH++WJjYyVJnp6eqc7LmLUAAAAAbkmNycMzuwqpalMhs2sAAPbi6empoKAgnT59WpIUEBAgh8ORybUC/nkSEhJ05swZBQQEyMsr9VQsyVoAAAAAAIB/ofz580uSlbAFcGd4eHioSJEiafpChGQtAAAAAADAv5DD4VCBAgWUN29eXbt2LbOrA/xj+fj4yMMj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nXdWa5VKJUly4YUX5uc//3kOPvjgtz5DAAAAAID3gLr2bnjCCSfkrrvuykc+8pEMGzYslUolxxxzTF5++eU899xz2WOPPXLMMcesybkCAAAAALxrtXtlbadOnXLTTTfl0ksvzSabbJKhQ4dm0aJF2XrrrXPZZZfluuuuS21t7ZqcKwAAAADAu1a7VtYuXLgwJ5xwQnbZZZccdNBBOeigg9b0vAAAAAAA3lPatbK2a9euueCCC/LCCy+s6fkAAAAAALwntfsyCCNHjsxDDz20JucCAAAAAPCe1e6w9qyzzsqVV16Ziy66KI2NjWtyTgAAAAAA7zntumZtkhxyyCGpqanJl770pUycODEbbrhhunbt2mJMpVLJ/fff/5YnCQAAAADwbtfusLZ3795Zb731svnmm6/J+QAAAAAAvCe1O6y944471uA0AAAAAADe29p9zVoAAAAAANacdq+sTZKmpqb87//+b2644YY888wzSZJBgwZlzz33zOc///nU1taukUkCAAAAALzbtXtlbX19fXbeeeccdthhueWWW7J48eIsXrw4t956aw499NB86EMfyty5c9fkXAEAAAAA3rXaHdaecMIJueeee/I///M/mTNnTu69997ce++9mT17ds4999xMnz49J5xwwpqcKwAAAADAu1a7w9prrrkmRx11VI466qistdZa1fpaa62VI488MkceeWR++ctfrpFJAgAAAAC827U7rH3ppZey+eabt3n70KFD8/LLL7f37gEAAAAA3lPaHdZuuummufbaa9u8/dprr82QIUPae/cAAAAAAO8p7Q5rjzrqqNxyyy3ZY489csstt+Tpp5/O008/nZtvvjmf/OQnc+utt2bChAlrcq4AAAAAAO9ade3d8Kijjsrs2bPz7W9/OzfffHOL29Zaa62cdNJJOfLII9/yBAEAAAAA3gvaHdYmycknn5wJEybktttuyzPPPJMkGTRoUMaMGZM+ffqskQkCAAAAALwXvKWwNkn69OmT/ffff03MBQAAAADgPavd16y97bbbcvzxx7d5+wknnJDf/e537b17AAAAAID3lHaHtaeeemr+8Y9/tHn7zJkzc9ppp7X37gEAAAAA3lPaHdY++OCD2WGHHdq8fbvttssDDzzQ3rsHAAAAAHhPaXdYu2jRojQ0NKz09tdee629dw8AAAAA8J7S7rB2q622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KYqi6OhJAAAAAAC819W8+RAAAAAAAN5uwloAAAAAgBIQ1gK8C1Uqlfz6179e42OB1i3fR08//XQqlUpmzJjRoXMCAAD+/QhrWS133nlnamtr88lPfrKjpwL/Ng455JBUKpVUKpV06tQpm266ab75zW+msbHxbXvMf/7zn9l9993X+Fgoo+V7bK211srGG2+cr3/963n99dc7emrQIZbvieX/Pf744/nDH/6QT33qUxkwYMBqvVh3//3359Of/nT69u2bLl26ZPDgwdlvv/0ye/bst3dn4N9MW+dLd9xxRyqVSl599dUVthk8eHDOOuusFrXbb789e+yxR9Zbb71069YtW2yxRb7yla9k5syZb+PsASgDYS2r5eKLL87RRx+dP/zhD3n++ec7bB4NDQ0d9tjQHrvttlv++c9/5rHHHstXvvKVnHzyyfnOd76zwrg19dzu37//Kr+78OqMhbJa2mNPPvlkvv/97+eCCy7I5MmTO3pa0GGW9sTy/zbeeOMsWLAgI0aMyA9+8INVvq85c+Zk1113Te/evXPzzTfnkUceyaWXXpoBAwZkwYIFb9s+LF68+G27b3i7rInzpQsuuCBjxoxJ//7988tf/jJ/+9vfcv7556e+vj5nnnnmGp4xAGUjrGWVzZ8/P1dddVWOPPLIfPKTn8xll13W4vbrrrsu2223Xbp06ZI+ffpkr732qt62aNGiHHvssRk4cGA6d+6cTTfdNBdffHGS5LLLLss666zT4r5+/etfp1KpVD8/+eSTs8022+Siiy7KxhtvnC5duiRJbrrppnzoQx/KOuusk/XWWy977rlnnnjiiRb39dxzz+WAAw5I7969s/baa2fUqFH5y1/+kqeffjo1NTWZPn16i/FnnXVWBg0alObm5rf6JYOqzp07p3///hk0aFCOPPLIjBkzJtdee20OOeSQjBs3LqeffnoGDBiQzTffPEnyj3/8I/vuu2/WWWed9O7dO5/5zGfy9NNPt7jPSy65JFtuuWU6d+6cDTbYIBMmTKjetvxqqYaGhkyYMCEbbLBBunTpkkGDBmXKlCmtjk2SBx98MB/72MfStWvXrLfeevmP//iPzJ8/v3r70jl/97vfzQYbbJD11lsv//mf/+mkmg61tMcGDhyYcePGZcyYMbn11luTJM3NzZkyZUo23njjdO3aNSNGjMgvfvGLFts//PDD2XPPPdOzZ8/06NEjH/7wh6u/T/7617/m4x//ePr06ZNevXpl9OjRuffee9/xfYTVsbQnlv9XW1ub3XffPaeddlqL47Q3M23atNTX1+eiiy7Ktttum4033ji77LJLvv/972fjjTeujltZHzU3N+eb3/xmNtpoo3Tu3DnbbLNNbrrppuq2Sy8fctVVV2X06NHp0qVLLr/88iTJRRddlGHDhqVLly4ZOnRofvjDH66hrxKsWW92vrQqnnvuuUycODETJ07MJZdcko9+9KMZPHhwPvKRj+Siiy7KSSedtOYnDkCpCGtZZT//+c8zdOjQbL755jnooINyySWXpCiKJMkNN9yQvfbaK3vssUfuu+++TJ06Ndtvv31124MPPjg/+9nPcs455+SRRx7JBRdckO7du6/W4z/++OP55S9/mV/96lfV6wAuWLAgkyZNyvTp0zN16tTU1NRkr732qgat8+fPz+jRozNz5sxce+21uf/++/P1r389zc3NGTx4cMaMGZNLL720xeNceumlOeSQQ1JToz14+3Tt2rW6inbq1Kl59NFHc+utt+b666/P4sWLM3bs2PTo0SN//OMfM23atHTv3j277bZbdZvzzjsv//mf/5n/+I//yIMPPphrr702m266aauPdc455+Taa6/Nz3/+8zz66KO5/PLLM3jw4FbHLliwIGPHjs26666bv/71r7n66qtz2223tQiCkyV/mvfEE0/k9ttvz49//ONcdtll7TohgbfDQw89lD//+c/p1KlTkmTKlCn5yU9+kvPPPz8PP/xwjjnmmBx00EH5/e9/nySZOXNmPvKRj6Rz58753e9+l3vuuSeHHXZY9VIl8+bNy/jx4/OnP/0pd911VzbbbLPssccemTdvXoftI7yT+vfvn8bGxlxzzTXVY783erM+Ovvss3PmmWfmu9/9bh544IGMHTs2n/70p/PYY4+1uJ///u//zn/913/lkUceydixY3P55ZfnpJNOyumnn55HHnkk3/rWt/KNb3wjP/7xj9/2/YbVtbLzpVV19dVXp6GhIV//+tdbvf2Ni1wAeBcqYBV98IMfLM4666yiKIpi8eLFRZ8+fYrbb7+9KIqi2GmnnYrPf/7zrW736KOPFkmKW2+9tdXbL7300qJXr14tatdcc02x/NNz8uTJxVprrVXMnj17pXOcM2dOkaR48MEHi6IoigsuuKDo0aNH8dJLL7U6/qqrrirWXXfd4vXXXy+KoijuueeeolKpFE899dRKHwdWx/jx44vPfOYzRVEURXNzc3HrrbcWnTt3Lr761a8W48ePL/r161csWrSoOv6nP/1psfnmmxfNzc3V2qJFi4quXbsWN998c1EURTFgwIDihBNOaPMxkxTXXHNNURRFcfTRRxcf+9jHWtxfW2N/9KMfFeuuu24xf/786u033HBDUVNTU8yaNau6P4MGDSoaGxurY/bZZ59iv/32W/UvCqxB48ePL2pra4u111676Ny5c5GkqKmpKX7xi18Ur7/+etGtW7fiz3/+c4ttDj/88OKAAw4oiqIojjvuuGLjjTcuGhoaVunxmpqaih49ehTXXXddtbZ8Hz311FNFkuK+++5bI/sHq2v5nlj6b++9915h3PLP2zdz/PHHF3V1dUXv3r2L3XbbrTjjjDOqvxeK4s37aMCAAcXpp5/eorbddtsVRx11VFEUy/pm6bHmUkOGDCmuuOKKFrVTTz212GmnnVZp3vBOWtn50u23314kKV555ZUVths0aFDx/e9/vyiKojjyyCOLnj17vkMzBqCMLB1klTz66KO5++67c8ABByRJ6urqst9++1UvZTBjxozsuuuurW47Y8aM1NbWZvTo0W9pDoMGDcr666/fovbYY4/lgAMOyCabbJKePXtWVws+++yz1cfedttt07t371bvc9y4camtrc0111yTZMklGXbZZZc2Vx1Ce11//fXp3r17unTpkt133z377bdfTj755CTJ8OHDqysAkyVv4vL444+nR48e6d69e7p3757evXvn9ddfzxNPPJHZs2fn+eefb7Pn3uiQQw7JjBkzsvnmm2fixIm55ZZb2hz7yCOPZMSIEVl77bWrtZ133jnNzc159NFHq7Utt9wytbW11c832GADbzJDh9pll10yY8aM/OUvf8n48eNz6KGH5nOf+1wef/zxvPbaa/n4xz9e7afu3bvnJz/5SfXPs2fMmJEPf/jDWWuttVq97xdeeCFHHHFENttss/Tq1Ss9e/bM/Pnzq79roIyW9sTSf+ecc84qbfetb32rRa8sfZ6ffvrpmTVrVs4///xsueWWOf/88zN06NA8+OCDSVbeR3Pnzs3zzz+fnXfeuUV95513ziOPPNKiNmrUqOrHCxYsyBNPPJHDDz+8xZxOO+20FS57BR3tzc6XVlVRFC0uBwfAe09dR0+Afw8XX3xxGhsbM2DAgGqtKIp07tw55557brp27drmtiu7LUlqampW+POg1q59uXx4tNSnPvWpDBo0KBdeeGEGDBiQ5ubmbLXVVtU/FX+zx+7UqVMOPvjgXHrppfnsZz+bK664ImefffZKt4H22GWXXXLeeeelU6dOGTBgQOrqlv34feNze/78+Rk5cmT1Wn3LW3/99Vf7Eh0f+MAH8tRTT+W3v/1tbrvttuy7774ZM2bMCtfsXB1vPBmvVCqu80yHWnvttauXArnkkksyYsSIXHzxxdlqq62SLLlcz4Ybbthim6VvrPdmvyvGjx+fl156KWeffXYGDRqUzp07Z6eddvJml5Ta8j2xOr785S9n3333rX6+/LHfeuutl3322Sf77LNPvvWtb2XbbbfNd7/73fz4xz9+0z5anXkvtfR66RdeeGF22GGHFuOWf8EQyuDNzpd69uyZJKmvr1/hUgavvvpqevXqlSR5//vfn/r6+vzzn//MBhts8I7NH4DysLKWN9XY2Jif/OQnOfPMM1us0Lj//vszYMCA/OxnP8vWW2+dqVOntrr98OHD09zcXL024Butv/76mTdvXot3E156TdqVeemll/Loo4/mxBNPzK677pphw4bllVdeaTFm6623zowZM/Lyyy+3eT9f/OIXc9ttt+WHP/xhGhsb89nPfvZNHxtW19KT5ve9730tgtrWfOADH8hjjz2Wvn37ZtNNN23xr1evXunRo0cGDx7cZs+1pmfPntlvv/1y4YUX5qqrrsovf/nLVvti2LBhuf/++1v047Rp01JTU1N98zMou5qamhx//PE58cQTs8UWW6Rz58559tlnV+ingQMHJlnyu+KPf/xjm2+SN23atEycODF77LFH9U39XnzxxXdyl+Ad07t37xZ90tbvrE6dOmXIkCHV3xcr66OePXtmwIABmTZtWov6tGnTssUWW7Q5l379+mXAgAF58sknV+jf5d/YDDraqpwvbbbZZqmpqck999zTYtsnn3wy9fX1ef/7358k2XvvvdOpU6ecccYZrT7Wq6+++nbvDgAdzMpa3tT111+fV155JYcffnj1Fd+lPve5z+Xiiy/Od77zney6664ZMmRI9t9//zQ2NubGG2/Msccem8GDB2f8+PE57LDDcs4552TEiBF55plnMnv27Oy7777ZYYcd0q1btxx//PGZOHFi/vKXv6zSGxWtu+66WW+99fKjH/0oG2ywQZ599tn893//d4sxBxxwQL71rW9l3LhxmTJlSjbYYIPcd999GTBgQHbaaackS8KpHXfcMccee2wOO+ywNbYyBNrr85//fL7zne/kM5/5TPWds5955pn86le/yte//vVstNFGOfnkk/PlL385ffv2ze6775558+Zl2rRpOfroo1e4v+9973vZYIMNsu2226ampiZXX311+vfv3+obVHz+85/P5MmTM378+Jx88smZM2dOjj766HzhC19Iv3793oG9hzVjn332yde+9rVccMEF+epXv5pjjjkmzc3N+dCHPpT6+vpMmzYtPXv2zPjx4zNhwoT8z//8T/bff/8cd9xx6dWrV+66665sv/322XzzzbPZZpvlpz/9aUaNGpW5c+fma1/7mt8V/NuaP39+Hn/88ernTz31VGbMmJHevXvnfe97X6vbXH/99bnyyiuz//775/3vf3+Kosh1112XG2+8sfpGrW/WR1/72tcyefLkDBkyJNtss00uvfTSzJgxo9W/IlneKaeckokTJ6ZXr17ZbbfdsmjRokyfPj2vvPJKJk2atOa+MPAWrMr50pe//OV88YtfzFe+8pXU1dVl+PDh+cc//pFjjz02O+64Yz74wQ8mSQYOHJjvf//7mTBhQubOnZuDDz44gwcPznPPPZef/OQn6d69e84888yO2E0A3iFW1vKmLr744owZM2aFA49kycHH9OnT07t371x99dW59tprs8022+RjH/tY7r777uq48847L3vvvXeOOuqoDB06NEcccUR1JUbv3r3zv//7v7nxxhszfPjw/OxnP6tey3NlampqcuWVV+aee+7JVlttlWOOOSbf+c53Wozp1KlTbrnllvTt2zd77LFHhg8fnm9/+9sr/Onc4YcfnoaGhhx22GHt+ArBmtWtW7f84Q9/yPve97589rOfzbBhw3L44Yfn9ddfr/4J3fjx43PWWWflhz/8YbbccsvsueeeK7yj9lI9evTIGWeckVGjRmW77bbL008/nRtvvLHVyyl069YtN998c15++eVst9122XvvvbPrrrvm3HPPfVv3Gda0urq6TJgwIWeccUaOO+64fOMb38iUKVMybNiw7LbbbrnhhhuqK/PWW2+9/O53v8v8+fMzevTojBw5MhdeeGH1ch8XX3xxXnnllXzgAx/IF77whUycODF9+/btyN2Ddps+fXq23XbbbLvttkmSSZMmZdttt81JJ53U5jZbbLFFunXrlq985SvZZpttsuOOO+bnP/95LrroonzhC19I8uZ9NHHixEyaNClf+cpXMnz48Nx000259tprs9lmm610vl/84hdz0UUX5dJLL83w4cMzevToXHbZZVbWUiqrcr70wAMP5Oyzz8748eNz7LHHZsstt8whhxySrbfeOtddd12L69QeddRRueWWWzJz5szstddeGTp0aL74xS+mZ8+e+epXv/pO7hoAHaBSvPFiofAedOqpp+bqq6/OAw880NFTAQAAAOA9yspa3tPmz5+fhx56KOeee26rfz4OAAAAAO8UYS3vaRMmTMjIkSPz0Y9+1CUQAAAAAOhQLoMAAAAAAFACVtYCAAAAAJSAsBYAAAAAoASEtQAAAAAAJSCsBQAAAAAoAWEtAAAAAEAJCGsBAFbRZZddlkqlkqeffrqjpwIAALwLCWsBgFJaGoxWKpX86U9/WuH2oigycODAVCqV7Lnnnqt9/z/84Q9z2WWXrYGZAgAArBnCWgCg1Lp06ZIrrrhihfrvf//7PPfcc+ncuXO77rc9Ye0XvvCFLFy4MIMGDWrXYwIAAKyMsBYAKLU99tgjV199dRobG1vUr7jiiowcOTL9+/d/2+ewYMGCJEltbW26dOmSSqXytj8mAADw3iOsBQBK7YADDshLL72UW2+9tVpraGjIL37xixx44IErjG9ubs5ZZ52VLbfcMl26dEm/fv3ypS99Ka+88kp1zODBg/Pwww/n97//ffVSCx/96EeTLLv8wu9///scddRR6du3bzbaaKMWt73xmrW//e1vM3r06PTo0SM9e/bMdttt12I18GOPPZbPfe5z6d+/f7p06ZKNNtoo+++/f+rr69fgVwoAAPh3V9fREwAAWJnBgwdnp512ys9+9rPsvvvuSZaEo/X19dl///1zzjnntBj/pS99KZdddlkOPfTQTJw4MU899VTOPffc3HfffZk2bVrWWmutnHXWWTn66KPTvXv3nHDCCUmSfv36tbifo446Kuuvv35OOumk6sra1lx22WU57LDDsuWWW+a4447LOuusk/vuuy833XRTDjzwwDQ0NGTs2LFZtGhRjj766PTv3z8zZ87M9ddfn1dffTW9evVaw18xAADg35WwFgAovQMPPDDHHXdcFi5cmK5du+byyy/P6NGjM2DAgBbj/vSnP+Wiiy7K5Zdf3mLV7S677JLddtstV199dQ488MCMGzcuJ554Yvr06ZODDjqo1cfs3bt3pk6dmtra2jbnVV9fn4kTJ2b77bfPHXfckS5dulRvK4oiSfK3v/0tTz31VK6++ursvffe1dtPOumkdn0tAACAdy+XQQAASm/ffffNwoULc/3112fevHm5/vrrW70EwtVXX51evXrl4x//eF588cXqv5EjR6Z79+65/fbbV/kxjzjiiJUGtUly6623Zt68efnv//7vFkFtkup1bZeunL355pvz2muvrfLjAwAA7z1W1gIApbf++utnzJgxueKKK/Laa6+lqampxSrVpR577LHU19enb9++rd7P7NmzV/kxN9544zcd88QTTyRJttpqq5Xez6RJk/K9730vl19+eT784Q/n05/+dA466CCXQAAAAFoQ1gIA/xYOPPDAHHHEEZk1a1Z23333rLPOOiuMaW5uTt++fXP55Ze3eh/rr7/+Kj9e165d2zvVFZx55pk55JBD8pvf/Ca33HJLJk6cmClTpuSuu+6qvnkZAACAsBYA+Lew11575Utf+lLuuuuuXHXVVa2OGTJkSG677bbsvPPObxq2Lr1MwVsxZMiQJMlDDz2UTTfddKVjhw8fnuHDh+fEE0/Mn//85+y88845//zzc9ppp73leQAAAO8OrlkLAPxb6N69e84777ycfPLJ+dSnPtXqmH333TdNTU059dRTV7itsbExr776avXztddeu8Xn7fGJT3wiPXr0yJQpU/L666+3uG3pG4zNnTs3jY2NLW4bPnx4ampqsmjRorf0+AAAwLuLlbUAwL+N8ePHr/T20aNH50tf+lKmTJmSGTNm5BOf+ETWWmutPPbYY7n66qtz9tlnV691O3LkyJx33nk57bTTsummm6Zv37752Mc+tlrz6dmzZ77//e/ni1/8YrbbbrsceOCBWXfddXP//ffntddey49//OP87ne/y4QJE7LPPvvk/e9/fxobG/PTn/40tbW1+dznPtfurwUAAPDuI6wFAN5Vzj///IwcOTIXXHBBjj/++NTV1WXw4ME56KCDsvPOO1fHnXTSSXnmmWdyxhlnZN68eRk9evRqh7VJcvjhh6dv37759re/nVNPPTVrrbVWhg4dmmOOOSZJMmLEiIwdOzbXXXddZs6cmW7dumXEiBH57W9/mx133HGN7TcAAPDvr1Is/Rs9AAAAAAA6jGvWAgAAAACUgLAWAAAAAKAEhLUAAAAAACUgrAUAAAAAKAFhLQAAAABACQhrAQAAAABKQFgLAAAAAFACwloAAAAAgBIQ1gIAAAAAlICwFgAAAACgBIS1AAAAAAAlIKwFAAAAACgBYS0AAAAAQAn8/+QCy7g/AejuAAAAAElFTkSuQmCC\n"
          },
          "metadata": {}
        }
      ]
    }
  ]
}