"""
Integration layer for TalentLens.

Connects the three team modules into one pipeline:

    OCR Agent (Vishwesh)            -> integration.ocr_agent
    Resume Screening Agent (Mitul)  -> core.legacy.* (LangGraph nodes in core.graph)
    Interview Question Agent (Divya)-> integration.interview_agent

The data passed between agents is defined in integration.contracts, which also
validates each handoff so that integration errors surface early and clearly.
"""
