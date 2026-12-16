# 本模块负责文档的加载和拆分
import hashlib
import os
import sys
from datetime import datetime

# 将项目根目录加入 sys.path，保证直接运行本脚本时能导入 base、rag_qa 等顶层包
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 必须在导入其他任何三方库之前预加载新版 MSVC 运行库，
# 否则 Anaconda 自带的旧版 DLL 会先被加载，导致 onnxruntime 初始化失败
from rag_qa.edu_document_loaders.edu_ocr import preload_msvc_runtime
preload_msvc_runtime()

from langchain_community.document_loaders import TextLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document

from base.config import Config
from base.logger import logger
from rag_qa.edu_document_loaders.edu_docloader import OCRDOCLoader
from rag_qa.edu_document_loaders.edu_imgloader import OCRIMGLoader
from rag_qa.edu_document_loaders.edu_pdfloader import OCRPDFLoader
from rag_qa.edu_document_loaders.edu_pptloader import OCRPPTLoader
from rag_qa.edu_text_spliter.edu_chinese_recursive_text_splitter import ChineseRecursiveTextSplitter

# 定义不同文档加载需要使用的加载器
document_loaders = {
    # 文本文件使用 TextLoader
    ".txt": TextLoader,
    # PDF 文件使用 OCRPDFLoader
    ".pdf": OCRPDFLoader,
    # Word 文件使用 OCRDOCLoader
    ".docx": OCRDOCLoader,
    # PPT 文件使用 OCRPPTLoader
    ".ppt": OCRPPTLoader,
    # PPTX 文件使用 OCRPPTLoader
    ".pptx": OCRPPTLoader,
    # JPG 文件使用 OCRIMGLoader
    ".jpg": OCRIMGLoader,
    # PNG 文件使用 OCRIMGLoader
    ".png": OCRIMGLoader,
    # Markdown 文件使用 UnstructuredMarkdownLoader
    ".md": UnstructuredMarkdownLoader
}


# 加载指定目录下的所有文档
def load_documents_from_directory(directory_path: str) -> [Document]:
    # 定义list收集文档
    documents = []

    # 从目录中截取到文档所属学科(来源)
    source = os.path.basename(directory_path).split('_')[0]

    # for root , _ ,files in os.walk(directory_path): 递归遍历一个目录(包含子目录)下的所有文件
    # root: 当前正在遍历的目录
    # _: 当前目录下的子目录
    # files: 当前目录下的子文件

    # 遍历一个目录(子目录)下的所有文档
    for root, _, files in os.walk(directory_path):
        for filename in files:
            # 获取文件全路径
            file_path = os.path.join(root, filename)

            # 获取文件类型, 如果是系统不支持的类型, 直接跳过并给出提示
            file_type = os.path.splitext(filename)[1]
            if file_type not in list(document_loaders.keys()):
                logger.info(f"{file_path}文件不支持加载")
                continue

            # 获取当前文件对应的文档加载器, 并完成文档加载
            loader_class = document_loaders[file_type]
            if file_type == ".txt":
                loader = loader_class(file_path, encoding="utf-8")
            else:
                loader = loader_class(file_path)
            docs = loader.load()

            # 跟每个文档添加四个元数据, 方便后期使用
            for doc in docs:
                doc.metadata["source"] = source  # 文档来源
                doc.metadata["file_path"] = file_path  # 文档路径
                doc.metadata["file_type"] = file_type  # 文档类型
                doc.metadata["timestamp"] = datetime.now().isoformat()  # 时间戳

            # 收集文档
            documents.extend(docs)

    # 返回文档
    return documents


# 将文档切分为父子块：检索时用子块向量匹配，返回对应的父块作为上下文
def process_documents(documents):
    conf = Config()
    parent_splitter = ChineseRecursiveTextSplitter(
        chunk_size=conf.PARENT_CHUNK_SIZE,
        chunk_overlap=conf.CHUNK_OVERLAP,
    )
    child_splitter = ChineseRecursiveTextSplitter(
        chunk_size=conf.CHILD_CHUNK_SIZE,
        chunk_overlap=conf.CHUNK_OVERLAP,
    )

    child_documents = []
    for doc in documents:
        parent_chunks = parent_splitter.split_text(doc.page_content)
        for parent_content in parent_chunks:
            parent_id = hashlib.md5(parent_content.encode("utf-8")).hexdigest()
            for child_content in child_splitter.split_text(parent_content):
                child_documents.append(Document(
                    page_content=child_content,
                    metadata={
                        **doc.metadata,
                        "parent_id": parent_id,
                        "parent_content": parent_content,
                    },
                ))
    return child_documents


if __name__ == '__main__':
    # Windows 控制台默认 GBK 编码，无法打印 OCR 结果中的生僻字，改为 UTF-8 输出
    sys.stdout.reconfigure(encoding="utf-8")
    documents = load_documents_from_directory("D:/Python/project/eduRAG/data/ai_data")
    for document in documents:
        print(document)