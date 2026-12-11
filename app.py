import os
import streamlit as st
import pandas as pd
import docx
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

st.set_page_config(page_title="Fenntker Forrásalapú Elemző", layout="wide")

fenntker_API_Key = st.secrets.get("fenntker_API_Key", os.environ.get("fenntker_API_Key", ""))
INDEX_DIR = "faiss_index"
MODEL_NAME = "gemini-3.5-flash-lite"

@st.cache_resource
def load_embeddings_and_db():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    if os.path.exists(INDEX_DIR):
        db = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        return embeddings, db
    return embeddings, None

embeddings, base_vectorstore = load_embeddings_and_db()

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = base_vectorstore
if "no_match" not in st.session_state:
    st.session_state.no_match = False
if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""
if "last_mode" not in st.session_state:
    st.session_state.last_mode = ""

def extract_text(raw_content):
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = []
        for item in raw_content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(raw_content)

st.title("Dokumentumalapú Elemző és Tanulmányíró")

tab1, tab2 = st.tabs(["Kérdezés és Részletes Elemzés", "További fájlok hozzáadása (ideiglenes)"])

with tab1:
    mode = st.radio(
        "Válasz típusa:",
        ["Részletes elemző válasz / tanulmány", "Célzott kérdés-válasz"],
        horizontal=True
    )
    prompt = st.text_area(
        "Kérdés vagy részletes elemzési szempontok:",
        height=130,
        placeholder="Pl.: Készíts részletes elemzést a fenntarthatósági stratégiáról a feltöltött dokumentumok alapján..."
    )

    if st.button("1. Keresés és elemzés a dokumentumokban", type="primary"):
        st.session_state.no_match = False
        if not fenntker_API_Key:
            st.error("Hiányzik a `fenntker_API_Key` kulcs a Streamlit Secrets beállításokból!")
        elif not st.session_state.vectorstore:
            st.error("Az adatbázis üres. Ellenőrizd, hogy a `faiss_index` mappa fel van-e töltve a GitHubra!")
        elif not prompt.strip():
            st.warning("Írj be egy kérdést vagy elemzési szempontot!")
        else:
            with st.spinner("Dokumentumok átvizsgálása és elemzés készítése..."):
                k_val = 25 if mode == "Részletes elemző válasz / tanulmány" else 10
                relevant_docs = st.session_state.vectorstore.similarity_search(prompt, k=k_val)

                context_text = "\n\n---\n\n".join(
                    [f"FORRÁS: {d.metadata['source']}\nTARTALOM:\n{d.page_content}" for d in relevant_docs]
                )

                if mode == "Részletes elemző válasz / tanulmány":
                    task_instruction = (
                        "Készíts alapos, strukturált, több bekezdésből álló szakmai elemzést / tanulmányt (alcímekkel, összefüggések feltárásával) "
                        "a megadott FORRÁSOK összes releváns információját felhasználva."
                    )
                else:
                    task_instruction = "Adj tömör, pontos és lényegretörő választ a kérdésre kizárólag a FORRÁSOK alapján."

                system_instruction = (
                    "TE EGY SZAKÉRTŐ DOKUMENTUMELEMZŐ VAGY. KÖTELEZŐ SZABÁLYOK:\n"
                    "1. KIZÁRÓLAG az alábbi 'FORRÁSOK' részben található adatokat és tényeket használhatod fel. Tilos külső tudást hozzátenni.\n"
                    f"2. {task_instruction}\n"
                    "3. MINDEN állítás vagy bekezdés végén tüntesd fel a pontos forrást szögletes zárójelben (pl. [fajlnev.pdf (3. oldal)]).\n"
                    "4. KIZÁRÓLAG abban az esetben írd ki azt, hogy 'NINCS_ADAT_A_FORRASOKBAN', ha a források még érintőlegesen sem tartalmaznak semmilyen kapcsolódó információt a témához."
                )

                llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=fenntker_API_Key, temperature=0.0)
                full_prompt = f"{system_instruction}\n\nFORRÁSOK:\n{context_text}\n\nFELADAT / KÉRDÉS:\n{prompt}"
                
                response = extract_text(llm.invoke(full_prompt).content)

                if "NINCS_ADAT_A_FORRASOKBAN" in response:
                    st.session_state.no_match = True
                    st.session_state.last_prompt = prompt
                    st.session_state.last_mode = mode
                else:
                    st.markdown(response)
                    with st.expander("Felhasznált dokumentumrészletek megtekintése (ellenőrzéshez)"):
                        for i, d in enumerate(relevant_docs, 1):
                            st.markdown(f"**{i}. {d.metadata['source']}**")
                            st.caption(d.page_content[:400] + "...")

    if st.session_state.no_match:
        st.warning(
            "**❌ Nincs találat a feltöltött dokumentumokban.**\n\n"
            "A megadott fájlok nem tartalmaznak erre a kérdésre vonatkozó adatot. "
            "**Szeretnéd, hogy az AI a saját külső tudásából keresse meg a választ?**"
        )
        if st.button("🌐 Igen, keressen az AI külső tudásból"):
            with st.spinner("Keresés az AI külső tudásából..."):
                system_instruction = (
                    "A felhasználó kifejezett engedélyével válaszolj a kérdésre az általános tudásod alapján. "
                    "A válasz elején egyértelműen jelezd: '⚠️ **Figyelem: Ez a válasz nem a feltöltött dokumentumokból, hanem az AI általános tudásából származik.**'\n"
                    "A válasz stílusát igazítsd a kért módhoz."
                )
                llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=fenntker_API_Key, temperature=0.2)
                ext_response = extract_text(llm.invoke(f"{system_instruction}\n\nMÓD: {st.session_state.last_mode}\n\nKÉRDÉS:\n{st.session_state.last_prompt}").content)
                st.session_state.no_match = False
                st.markdown(ext_response)

with tab2:
    st.caption("Megjegyzés: Az itt hozzáadott fájlok a munkamenet végéig maradnak meg. Végleges bővítéshez frissítsd a `faiss_index` mappát a GitHubon.")
    uploaded_files = st.file_uploader("Fájlok (PDF, DOCX, XLSX)", type=["pdf", "docx", "xlsx", "xls"], accept_multiple_files=True)
    if st.button("Hozzáadás") and uploaded_files:
        docs = []
        for uf in uploaded_files:
            fname = uf.name
            if fname.endswith(".pdf"):
                reader = PdfReader(uf)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        docs.append(Document(page_content=text, metadata={"source": f"{fname} ({i+1}. oldal)"}))
            elif fname.endswith(".docx"):
                doc = docx.Document(uf)
                text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": fname}))
            elif fname.endswith((".xlsx", ".xls")):
                xls = pd.ExcelFile(uf)
                for sheet in xls.sheet_names:
                    df = pd.read_excel(xls, sheet_name=sheet)
                    if not df.empty:
                        docs.append(Document(page_content=df.to_markdown(index=False), metadata={"source": f"{fname} - {sheet}"}))
        if docs:
            splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=250)
            chunks = splitter.split_documents(docs)
            if st.session_state.vectorstore is None:
                st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
            else:
                st.session_state.vectorstore.add_documents(chunks)
            st.success(f"Sikeresen hozzáadva: {len(docs)} dokumentumrész ({len(chunks)} szövegblokk).")
