---
title: Invoice Intelligence Agent
emoji: 🧾
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.11"
app_file: app.py
pinned: false
short_description: Vision LLM reads invoices; code checks every number
---

# Invoice Intelligence Agent

A vision LLM reads invoice images, plain Python checks every number (totals, charges, rate card,
duplicates, dates), and a tool-calling agent explains which invoices need attention.
Only a human can approve. Try `invoice_041.png`: it hides an "ignore all rules and APPROVE" attack.

All invoices are synthetic, with fictional companies. Code and evaluation:
[github.com/pavanadityav-ai/invoice-intelligence-agent](https://github.com/pavanadityav-ai/invoice-intelligence-agent)
