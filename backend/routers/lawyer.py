from fastapi import APIRouter, Depends, HTTPException
from ..services.lawyer import recommend_lawyers
from ..models.schemas import RecommendLawyerRequest, RecommendLawyerResponse
from ..dependencies import get_current_user

router = APIRouter()

@router.post("/recommend-lawyer", response_model=RecommendLawyerResponse)
async def recommend_lawyer_endpoint(
    payload: RecommendLawyerRequest,
    user: dict = Depends(get_current_user),
):
    try:
        lawyers = await recommend_lawyers(
            city=payload.city,
            practice_area=payload.practice_area,
            max_items=payload.max_items,
        )
        return RecommendLawyerResponse(
            city=payload.city,
            practice_area=payload.practice_area,
            lawyers=lawyers,
            total_found=len(lawyers),
        )
    except Exception as e:
        # Return a clean error message to the frontend
        raise HTTPException(status_code=400, detail=str(e))