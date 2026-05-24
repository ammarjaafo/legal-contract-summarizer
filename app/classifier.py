LEGAL_LABELS = [
    "Scope of Services",
    "Payment and Invoicing",
    "Termination and Default",
    "Insurance Requirements",
    "Indemnification and Liability",
    "Compliance and Non-Discrimination",
    "Records and Audit",
    "Safety Requirements",
    "Subcontracting and Assignment",
    "Dispute Resolution",
    "Work Product Ownership",
    "Confidentiality and Data Protection",
    "Taxes and Regulatory Requirements",
    "Other Contract Conditions",
]

KEYWORD_RULES = {
      "Records and Audit": ["records", "audit", "books", "documents", "inspection", "invoice support", "support documentation", "materials available", "retain", "retention"],
    "Indemnification and Liability": ["indemnify", "indemnification", "liability", "damages", "liable", "reasonable costs incurred", "losses", "claims"],
    "Insurance Requirements": ["insurance", "coverage", "policy", "insured", "premiums", "workers compensation", "automobile liability", "commercial general liability"],
    "Payment and Invoicing": ["payment", "pay", "fee", "invoice", "reimbursement", "compensation", "billing", "overhead", "expenses", "progress payments", "final billing", "costs shall not exceed"],
    "Termination and Default": ["terminate", "termination", "default", "breach", "notice", "cancel", "convenience", "cure period"],
    "Compliance and Non-Discrimination": ["discrimination", "harassment", "employment", "laws", "regulations", "equal", "certification", "comply"],
    "Safety Requirements": ["safety", "osha", "hard hats", "safety vests", "vehicles", "traffic", "safe operation"],
    "Subcontracting and Assignment": ["subcontract", "subconsultant", "assignment", "assign", "subcontractor"],
    "Dispute Resolution": ["dispute", "committee", "governing board", "mediation", "arbitration", "negotiation", "unresolved claims"],
    "Work Product Ownership": ["work produced", "work product", "ownership", "copyright", "reproduce", "publish", "derivative", "software", "documentation", "intellectual property"],
    "Confidentiality and Data Protection": ["confidential", "confidentiality", "nondisclosure", "data protection", "non-public", "proprietary information"],
    "Taxes and Regulatory Requirements": ["tax", "taxes", "tin", "taxpayer", "irs", "regulatory", "government", "federal acquisition regulation"],
    "Scope of Services": ["scope of services", "services", "perform the work", "deliverables", "project", "personnel", "key personnel", "agreement is entered"],
}

def classify_by_keywords(summary: str) -> str | None:
    text = summary.lower()

    best_label = None
    best_score = 0

    for label, keywords in KEYWORD_RULES.items():
        score = sum(1 for keyword in keywords if keyword in text)

        if score > best_score:
            best_score = score
            best_label = label

    if best_score >= 1:
        return best_label

    return None



from transformers import pipeline

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=-1
)

def classify_summary(summary: str) -> str:
    keyword_label = classify_by_keywords(summary)

    if keyword_label:
        return keyword_label

    result = classifier(
        summary,
        candidate_labels=LEGAL_LABELS,
        multi_label=False,
    )

    return result["labels"][0]





def classify_summary(summary: str) -> str:
    label = classify_by_keywords(summary)

    if label:
        return label

    return "Other Contract Conditions"