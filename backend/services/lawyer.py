import asyncio
from apify_client import ApifyClient
from apify_client.errors import ApifyApiError

from ..config import settings
from ..models.schemas import LawyerResult

ACTOR_ID = "fanndev/lawrato-lawyer-directory-scraper"


def _run_actor_sync(city: str, max_items: int) -> list[dict]:
    client = ApifyClient(settings.apify_api_token)
    
    try:
        run = client.actor(ACTOR_ID).call(
            run_input={
                "mode": "directory",
                "city": city.lower(),
                "maxItems": max_items,
            }
        )
        
        # Compatibility shim for apify-client v1 (dict) vs v2 (object)
        dataset_id = (
            run.get("defaultDatasetId")
            if isinstance(run, dict)
            else getattr(run, "default_dataset_id", None)
        )
        
        if not dataset_id:
            raise RuntimeError("Apify actor run did not return a dataset ID.")
            
        return list(client.dataset(dataset_id).iterate_items())
        
    except ApifyApiError as e:
        # Catch specific Apify errors (like invalid token or actor not found)
        raise RuntimeError(f"Apify API Error: {str(e)}")
    except Exception as e:
        # Catch any other error
        raise RuntimeError(f"Failed to run Apify actor: {str(e)}")


async def recommend_lawyers(
    city: str,
    practice_area: str,
    max_items: int,
) -> list[LawyerResult]:
    raw_items = await asyncio.to_thread(_run_actor_sync, city, max_items)

    results: list[LawyerResult] = []
    for item in raw_items:
        areas: list[str] = item.get("practiceAreas") or []
        # Fuzzy match: check if the requested practice area is a substring of any of the lawyer's areas
        # (e.g., "family" will match "Family Law" or "Matrimonial / Family")
        #if not any(practice_area.lower() in a.lower() for a in areas):
           # continue
        results.append(
            LawyerResult(
                name=item.get("name", "Unknown"),
                experience_years=item.get("experienceYears"),
                practice_areas=areas,
                rating=item.get("rating"),
                profile_url=item.get("profileUrl"),
            )
        )

    # Sort by rating in descending order (handle None values by treating them as 0)
    results.sort(key=lambda x: x.rating if x.rating is not None else 0.0, reverse=True)

    return results