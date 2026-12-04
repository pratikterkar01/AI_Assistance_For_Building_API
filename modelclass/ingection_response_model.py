from pydantic import BaseModel
from typing import  List

class IngestResponse(BaseModel):
    status: str
    final_vector_db_result :List[dict]