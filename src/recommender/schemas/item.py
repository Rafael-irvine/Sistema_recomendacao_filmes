from pydantic import BaseModel, Field


class ItemCreate(BaseModel):
    title: str
    genres: list[str] = Field(default_factory=list)


class ItemRead(BaseModel):
    id: int
    title: str
    genres: list[str]
