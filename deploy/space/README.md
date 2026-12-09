---
title: PubMedQA Live
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
startup_duration_timeout: 15m
short_description: Live PubMed yes/no demo, not medical advice
---

# PubMedQA Live

Research demo, not medical advice.

The app searches PubMed, reranks abstracts with MedCPT, and answers yes, no, or maybe. `/` redirects to the page. `POST /ask` and `GET /health` stay available.

This process keeps two counters in memory. A restart clears both.

- `RAG_DAILY_LLM_CAP` defaults to 200 Gemini calls per Asia/Ho_Chi_Minh day. A question the score floor stops does not count. Over the cap the demo says `demo đã hết lượt hôm nay` and does not call Gemini. This cap is the cost backstop.
- `RAG_IP_HOURLY_CAP` defaults to 10 questions an hour for the rightmost `X-Forwarded-For` address.

The FAISS index is not in this image. Accuracy for the project is the 67.0% figure on the 50k index, reported in the GitHub README, not by this demo.

Source: https://github.com/tuankhoi1007/pubmedqa-rag
