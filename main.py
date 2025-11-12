import os
import re
import json
from typing import List, Dict
import PyPDF2
from openai import OpenAI
from pathlib import Path
import time

class TranscriptionCleaner:
    def __init__(self, openai_api_key: str):
        """
        Inicializa o limpador de transcrições
        
        Args:
            openai_api_key: Chave da API da OpenAI
        """
        self.client = OpenAI(api_key=openai_api_key)
        
        # Prompt para limpeza das transcrições
        self.cleaning_prompt = """
        Você é um especialista em processamento de texto para bases de conhecimento.
        
        Sua tarefa é limpar esta transcrição de aula de mentoria, mantendo apenas o conteúdo educacional relevante:
        
        REMOVER:
        - Gírias e expressões coloquiais
        - Hesitações (ah, eh, né, etc.)
        - Repetições desnecessárias
        - Conversas paralelas não relacionadas ao conteúdo
        - Cumprimentos e despedidas extensos
        - Referências muito específicas a pessoas presentes
        
        MANTER E ORGANIZAR:
        - Conceitos principais e explicações
        - Questionamentos importantes dos alunos
        - Respostas e soluções apresentadas
        - Exemplos práticos relevantes
        - Metodologias e frameworks mencionados
        - Dicas e insights valiosos
        
        FORMATO DE SAÍDA:
        Organize o conteúdo de forma clara e estruturada, com:
        - Tópicos principais
        - Subtópicos quando necessário
        - Perguntas e respostas destacadas
        - Exemplos práticos
        - Formato Markdown
        
        Transcrição original:
        """
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extrai texto de um arquivo PDF com tratamento robusto de encoding
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            
        Returns:
            Texto extraído do PDF
        """
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()
                        # Limpa caracteres problemáticos
                        page_text = self.clean_problematic_chars(page_text)
                        text += page_text + "\n"
                        print(f"Página {page_num + 1} processada: {len(page_text)} caracteres")
                    except Exception as e:
                        print(f"Erro na página {page_num + 1}: {e}")
                        continue
                        
        except Exception as e:
            print(f"Erro ao abrir o PDF: {e}")
            # Tenta método alternativo
            try:
                text = self.extract_text_alternative_method(pdf_path)
            except Exception as e2:
                print(f"Método alternativo também falhou: {e2}")
        
        return text
    
    def clean_problematic_chars(self, text: str) -> str:
        """
        Remove ou substitui caracteres problemáticos
        
        Args:
            text: Texto com possíveis caracteres problemáticos
            
        Returns:
            Texto limpo
        """
        if not text:
            return ""
            
        # Remove caracteres de controle e surrogates
        cleaned = ""
        for char in text:
            # Verifica se é um caractere válido
            try:
                char.encode('utf-8')
                # Remove surrogates
                if 0xD800 <= ord(char) <= 0xDFFF:
                    continue
                cleaned += char
            except UnicodeEncodeError:
                continue
        
        return cleaned
    
    def extract_text_alternative_method(self, pdf_path: str) -> str:
        """
        Método alternativo para extração usando pdfplumber
        """
        try:
            import pdfplumber
            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        page_text = self.clean_problematic_chars(page_text)
                        text += page_text + "\n"
                        print(f"Página {page_num + 1} processada (método alternativo)")
            return text
        except ImportError:
            print("pdfplumber não instalado. Execute: pip install pdfplumber")
            return ""
    
    def split_text_chunks(self, text: str, max_chunk_size: int = 25000) -> List[str]:
        """
        Divide o texto em chunks menores para processamento
        
        Args:
            text: Texto completo
            max_chunk_size: Tamanho máximo de cada chunk em caracteres
            
        Returns:
            Lista de chunks de texto
        """
        if not text.strip():
            return [""]
        
        print(f"Dividindo texto de {len(text)} caracteres em chunks de até {max_chunk_size} caracteres")
        
        chunks = []
        
        # Primeira tentativa: dividir por dupla quebra de linha (parágrafos)
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        if not paragraphs:
            # Se não há parágrafos, divide por quebra de linha simples
            paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
        
        current_chunk = ""
        
        for paragraph in paragraphs:
            # Se o parágrafo sozinho já é muito grande, divide ele
            if len(paragraph) > max_chunk_size:
                # Salva o chunk atual se não estiver vazio
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # Divide o parágrafo grande por frases
                sentences = self.split_large_paragraph(paragraph, max_chunk_size)
                chunks.extend(sentences)
                continue
            
            # Verifica se adicionar este parágrafo excederia o limite
            if len(current_chunk + "\n\n" + paragraph) > max_chunk_size:
                # Salva o chunk atual
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = paragraph
            else:
                # Adiciona ao chunk atual
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Adiciona o último chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        # Remove chunks vazios
        chunks = [chunk for chunk in chunks if chunk.strip()]
        
        print(f"Texto dividido em {len(chunks)} chunks")
        for i, chunk in enumerate(chunks):
            print(f"  Chunk {i+1}: {len(chunk)} caracteres")
        
        return chunks if chunks else [""]
    
    def split_large_paragraph(self, paragraph: str, max_size: int) -> List[str]:
        """
        Divide um parágrafo muito grande em chunks menores por frases
        
        Args:
            paragraph: Parágrafo para dividir
            max_size: Tamanho máximo de cada chunk
            
        Returns:
            Lista de chunks
        """
        # Divide por frases (pontos, exclamação, interrogação)
        sentences = re.split(r'[.!?]+\s+', paragraph)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Se a frase sozinha é muito grande, força a divisão por palavras
            if len(sentence) > max_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                # Divide por palavras como último recurso
                words = sentence.split()
                word_chunk = ""
                for word in words:
                    if len(word_chunk + " " + word) > max_size:
                        if word_chunk:
                            chunks.append(word_chunk.strip())
                        word_chunk = word
                    else:
                        word_chunk += " " + word if word_chunk else word
                
                if word_chunk:
                    chunks.append(word_chunk.strip())
                continue
            
            # Verifica se adicionar esta frase excederia o limite
            test_chunk = current_chunk + ". " + sentence if current_chunk else sentence
            if len(test_chunk) > max_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                current_chunk = test_chunk
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def clean_chunk_with_llm(self, chunk: str) -> str:
        """
        Limpa um chunk de texto usando LLM (nova API da OpenAI)
        
        Args:
            chunk: Chunk de texto para limpar
            
        Returns:
            Texto limpo
        """
        if not chunk.strip():
            return ""
        
        # Verifica o tamanho do chunk antes de enviar
        chunk_size = len(chunk)
        print(f"  Enviando chunk de {chunk_size} caracteres para limpeza...")
        
        # GPT-5 tem limite maior, mas ainda mantemos segurança
        if chunk_size > 50000:  # Limite de segurança aumentado para GPT-5
            print(f"  AVISO: Chunk muito grande ({chunk_size} chars), dividindo...")
            # Pega apenas a primeira parte
            chunk = chunk[:25000] + "..."
            
        try:
            response = self.client.chat.completions.create(
                model="gpt-5-2025-08-07",  # Modelo GPT-5 mais recente
                messages=[
                    {"role": "system", "content": self.cleaning_prompt},
                    {"role": "user", "content": chunk}
                ],
                max_completion_tokens=5000,  # Aumentado para aproveitar melhor o GPT-5
            )
            
            cleaned_text = response.choices[0].message.content.strip()
            print(f"  Chunk limpo: {len(cleaned_text)} caracteres")
            return cleaned_text
        
        except Exception as e:
            print(f"  Erro na limpeza do chunk: {e}")
            # Em caso de erro, retorna uma versão com limpeza básica
            return self.basic_text_cleaning(chunk)
    
    def basic_text_cleaning(self, text: str) -> str:
        """
        Limpeza básica usando regex (backup/complemento)
        
        Args:
            text: Texto para limpar
            
        Returns:
            Texto com limpeza básica
        """
        if not text:
            return ""
            
        # Remove múltiplos espaços em branco
        text = re.sub(r'\s+', ' ', text)
        
        # Remove hesitações comuns
        hesitations = [
            r'\bah+\b', r'\beh+\b', r'\bné\b', r'\btá\b', 
            r'\bentão assim\b', r'\btipo assim\b', r'\bsabe\b',
            r'\bokay\b', r'\bok\b', r'\bhumm+\b', r'\bahn+\b'
        ]
        for hesitation in hesitations:
            text = re.sub(hesitation, '', text, flags=re.IGNORECASE)
        
        # Remove repetições de palavras
        text = re.sub(r'\b(\w+)\s+\1\b', r'\1', text)
        
        # Remove marcadores de tempo se houver [00:00:00]
        text = re.sub(r'\[\d{2}:\d{2}:\d{2}\]', '', text)
        
        # Limpa espaços extras
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def process_transcription(self, input_path: str, output_path: str, use_llm: bool = True):
        """
        Processa a transcrição completa com streaming (chunk por chunk)
        
        Args:
            input_path: Caminho do arquivo de entrada (PDF ou TXT)
            output_path: Caminho do arquivo de saída
            use_llm: Se deve usar LLM para limpeza avançada
        """
        print(f"Iniciando processamento de {input_path}...")
        
        # Verifica se o arquivo existe
        if not os.path.exists(input_path):
            print(f"Erro: Arquivo {input_path} não encontrado!")
            return
        
        # Limpa/cria o arquivo de saída
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("")  # Limpa o arquivo
        
        # Extrai o texto
        if input_path.lower().endswith('.pdf'):
            text = self.extract_text_from_pdf(input_path)
        else:
            try:
                with open(input_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            except UnicodeDecodeError:
                # Tenta outros encodings
                encodings = ['latin-1', 'cp1252', 'iso-8859-1']
                for encoding in encodings:
                    try:
                        with open(input_path, 'r', encoding=encoding) as f:
                            text = f.read()
                        print(f"Arquivo lido com encoding: {encoding}")
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    print("Erro: Não foi possível ler o arquivo com nenhum encoding")
                    return
        
        print(f"Texto extraído: {len(text)} caracteres")
        
        if len(text) == 0:
            print("Erro: Nenhum texto foi extraído do arquivo!")
            return
        
        # Aplica limpeza básica primeiro
        text = self.basic_text_cleaning(text)
        print(f"Após limpeza básica: {len(text)} caracteres")
        
        if use_llm and text.strip():
            # Divide em chunks maiores para aproveitar o GPT-5
            chunks = self.split_text_chunks(text, max_chunk_size=25000)
            print(f"Dividido em {len(chunks)} chunks")
            print(f"Processamento será feito em streaming - salvando cada chunk processado")
            
            # Processa cada chunk e salva imediatamente
            total_processed_chars = 0
            successful_chunks = 0
            
            for i, chunk in enumerate(chunks):
                if chunk.strip():  # Só processa chunks não vazios
                    print(f"\nProcessando chunk {i+1}/{len(chunks)}...")
                    
                    cleaned_chunk = self.clean_chunk_with_llm(chunk)
                    
                    if cleaned_chunk:
                        # Salva o chunk imediatamente no arquivo
                        self.append_chunk_to_file(output_path, cleaned_chunk, i)
                        total_processed_chars += len(cleaned_chunk)
                        successful_chunks += 1
                        
                        print(f"  ✓ Chunk {i+1} salvo no arquivo ({len(cleaned_chunk)} caracteres)")
                    else:
                        print(f"  ✗ Chunk {i+1} vazio após limpeza")
                    
                    # Rate limiting ajustado para GPT-5
                    if i < len(chunks) - 1:  # Não espera no último
                        print(f"  Aguardando 1 segundo...")
                        time.sleep(1)
                else:
                    print(f"Chunk {i+1} vazio, pulando...")
            
            print(f"\n=== RESUMO DO PROCESSAMENTO ===")
            print(f"Chunks processados com sucesso: {successful_chunks}/{len(chunks)}")
            print(f"Total de caracteres no arquivo final: {total_processed_chars}")
            
        else:
            # Se não usar LLM, salva o texto com limpeza básica
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(text)
            print(f"Texto com limpeza básica salvo: {len(text)} caracteres")
        
        print(f"\nProcessamento concluído! Arquivo salvo em: {output_path}")
        
        # Mostra uma amostra do resultado final
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                sample = f.read(1000)  # Lê apenas os primeiros 1000 caracteres
                if sample:
                    print("\n--- AMOSTRA DO RESULTADO ---")
                    print(sample + "..." if len(sample) == 1000 else sample)
                    print("--- FIM DA AMOSTRA ---")
        except Exception as e:
            print(f"Erro ao ler amostra do arquivo: {e}")
    
    def append_chunk_to_file(self, output_path: str, chunk: str, chunk_index: int):
        """
        Adiciona um chunk processado ao arquivo de saída
        
        Args:
            output_path: Caminho do arquivo de saída
            chunk: Chunk limpo para adicionar
            chunk_index: Índice do chunk (para adicionar separadores)
        """
        try:
            with open(output_path, 'a', encoding='utf-8') as f:
                # Adiciona separador entre chunks (exceto no primeiro)
                if chunk_index > 0:
                    f.write("\n\n")
                
                f.write(chunk)
                
        except Exception as e:
            print(f"Erro ao salvar chunk no arquivo: {e}")
            # Cria backup em arquivo separado
            backup_file = f"{output_path}.chunk_{chunk_index}.backup"
            try:
                with open(backup_file, 'w', encoding='utf-8') as f:
                    f.write(chunk)
                print(f"Chunk salvo em backup: {backup_file}")
            except Exception as e2:
                print(f"Erro crítico - não foi possível salvar chunk: {e2}")

def main():
    """Função principal"""
    # Configurações - usando variável de ambiente para a API key
    try:
        OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
    except KeyError:
        print("ERRO: Variável de ambiente OPENAI_API_KEY não encontrada!")
        print("Configure com: export OPENAI_API_KEY='sua_chave_aqui'")
        return
    
    INPUT_FILE = "arquivo_inicial.pdf"  # Nome do seu arquivo
    OUTPUT_FILE = "transcricao_limpa.txt"
    
    # Inicializa o limpador
    cleaner = TranscriptionCleaner(OPENAI_API_KEY)
    
    # Processa a transcrição
    cleaner.process_transcription(
        input_path=INPUT_FILE,
        output_path=OUTPUT_FILE,
        use_llm=True  # False para usar apenas limpeza básica
    )

if __name__ == "__main__":
    main()