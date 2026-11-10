import os
import shutil
from app.vectorstore import vector_store
from app.config import STORAGE_DIR

def delete_session_data(session_id: str) -> bool:
    """
    Deletes all vector embeddings from ChromaDB and removes the dedicated
    session storage directories for both images and PDFs from disk.
    """

    try:
        vector_store.delete(where={"session_id": session_id})
    except Exception as e:
        raise RuntimeError(f"Failed to delete vectors from ChromaDB: {str(e)}")

    for subfolder in ["images", "pdfs"]:
        session_dir = os.path.join(STORAGE_DIR, subfolder, session_id)
        if os.path.exists(session_dir) and os.path.isdir(session_dir):
            try:
                shutil.rmtree(session_dir)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to delete session directory '{session_dir}': {str(e)}"
                )
    return True