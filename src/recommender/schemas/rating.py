from pydantic import BaseModel, ConfigDict, Field


class RatingCreate(BaseModel):
    item_id: int
    score: float = Field(ge=0.5, le=5.0, description="Nota dada pelo usuário ao item (0.5 a 5.0).")


class RatingRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    item_id: int
    score: float
