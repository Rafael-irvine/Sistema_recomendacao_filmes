from pydantic import BaseModel


class RecommendationItem(BaseModel):
    item_id: int
    title: str
    score: float


class RecommendationResponse(BaseModel):
    user_id: int
    items: list[RecommendationItem]
