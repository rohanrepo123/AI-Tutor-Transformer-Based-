📘 AI Tutor – Distributed NLP-Based Intelligent Tutoring System
AI-Powered Intelligent Tutoring System with Distributed NLP Architecture

This project presents an AI-powered intelligent tutoring system designed to deliver adaptive, pedagogy-aware, and topic-specific learning interactions. The system dynamically analyzes student queries to identify both the academic topic and the optimal teaching strategy (Explanation, Knowledge, or Socratic), enabling personalized tutoring at scale.

The architecture follows a distributed multi-node design optimized for GPU acceleration. The primary node (AI_Tutor_Main.ipynb) manages tutoring sessions, dialogue flow, scoring, and orchestration, while secondary GPU nodes handle computationally intensive NLP inference tasks through FastAPI-based REST services. This distributed execution achieves a 30–40% reduction in response latency and improves scalability and fault tolerance 

For Dataset visit to this link https://drive.google.com/drive/folders/1fbQ99lmMIXmMzRQUAKfSgz2hoQoZK8wd?usp=sharinghttps://drive.google.com/drive/folders/1fbQ99lmMIXmMzRQUAKfSgz2hoQoZK8wd?usp=sharingewrlfm;ksdcsdkk;cds;km;sdcvknkjsdbjsd

🔧 Core Capabilities

Dual-Stage Text Classification

Topic Classification across 8–15 academic domains using classical ML, deep learning, and transformer-based models

Tutor Mode Classification to select Explanation, Knowledge, or Socratic pedagogy

Achieves 95% test accuracy for topic classification and 97% validation accuracy for tutor mode prediction

Advanced NLP Preprocessing Pipeline

Text normalization, stopword filtering, lemmatization (SpaCy)

High-speed spelling correction using SymSpell for noisy, real-world inputs

Adaptive Tutoring Logic

Question retrieval from a structured JSON knowledge base

Difficulty-aware progression, hints, feedback, and performance-based scoring

LLM-Enhanced Response Generation

Integration with the Gemma Large Language Model

Mode-specific prompting ensures pedagogically valid explanations, factual responses, or Socratic guidance

Synthetic Dataset Engineering

Large-scale synthetic datasets with clean and typo-augmented variants to improve robustness

🏗️ System Architecture

Primary Node (GPU):

Session orchestration, prompt construction, scoring, and quality control

Secondary Nodes (GPU):

Topic detection API

Tutor mode prediction API

Context retrieval and distributed prompt assembly

🛠️ Tech Stack

Python, NLTK, SpaCy, SymSpell, Word2Vec, LSTM, Sentence-BERT, Scikit-learn, FastAPI, REST APIs, Gemma LLM, GPU Acceleration

🎯 Use Case

The system simulates a human-like intelligent tutor capable of adapting to student intent, subject context, and learning style. It is suitable for EdTech platforms, AI tutoring systems, and scalable personalized learning environments.

👥 Team & Contributions

Rohan (Orchestration Design, Model Implementation, DL Model Implementation,System Architecture, Data Collection)
Designed the distributed system architecture, implemented ML/DL classification models, built orchestration logic across GPU nodes, and curated synthetic datasets.

Hitansh Jain (Data Preprocessing, Secondary Node Execution, ML Model Implementation)
Led large-scale data preprocessing, deployed and managed the secondary GPU node, and contributed to ML and deep learning model development and optimization.