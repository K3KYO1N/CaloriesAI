from pydantic import BaseModel, Field
from typing import List, Optional

class Item(BaseModel):
    label: str = Field(..., description="food name, lowercase singular")
    portion_text: str
    unit_norm: str
    quantity_norm: float
    kcal_est_item: float
    rationale: str

class Estimation(BaseModel):
    items: list[Item]
    kcal_total_est: float

class APIResponse(BaseModel):
    ok: bool
    data: Optional[Estimation] = None
    explanation: Optional[str] = None
    error: Optional[str] = None