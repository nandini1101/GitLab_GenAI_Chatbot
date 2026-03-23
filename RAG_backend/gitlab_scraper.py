import os
import re
from pathlib import Path
from typing import List, Dict

class GitLabScraper:
    def __init__(self, repo_path: str = "./handbook"):
        self.repo_path = Path(repo_path)
        self.content_dirs = [
            self.repo_path / "content/handbook",
            self.repo_path / "content/direction" # User specified this, might be elsewhere or added later
        ]
        # Common locations for direction if not at root
        self.direction_fallbacks = [
            self.repo_path / "content/handbook/about/direction.md",
            self.repo_path / "content/handbook/product/direction"
        ]

    def clean_text(self, text: str) -> str:
        # Remove Hugo frontmatter if present
        if text.startswith('---'):
            parts = text.split('---', 2)
            if len(parts) >= 3:
                text = parts[2]
        
        # Remove multiple spaces and newlines
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def read_markdown_file(self, file_path: Path) -> str:
        """Read a single markdown file and return its content."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                return self.clean_text(content)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return ""

    def get_all_md_files(self, directory: Path) -> List[Path]:
        """Recursively get all .md files in a directory."""
        md_files = []
        if not directory.exists():
            print(f"Directory {directory} does not exist.")
            return md_files
            
        for root, _, files in os.walk(directory):
            for file in files:
                if file.endswith('.md'):
                    md_files.append(Path(root) / file)
        return md_files

    def sync(self, pages_per_source: int = 100) -> str:
        """Read markdown files from the local repository."""
        all_text = []
        files_processed = 0
        
        # 1. Process main content directories
        for content_dir in self.content_dirs:
            if content_dir.exists():
                print(f"Scanning directory: {content_dir}")
                md_files = self.get_all_md_files(content_dir)
                for md_file in md_files:
                    if files_processed >= pages_per_source:
                        break
                    content = self.read_markdown_file(md_file)
                    if content:
                        # Use relative path as source identifier
                        rel_path = md_file.relative_to(self.repo_path)
                        all_text.append(f"Source: {rel_path}\n{content}")
                        files_processed += 1
            else:
                print(f"Content directory {content_dir} not found.")

        # 2. Process fallbacks for direction if needed
        if files_processed < pages_per_source:
            for fallback in self.direction_fallbacks:
                if fallback.exists():
                    if fallback.is_file():
                        content = self.read_markdown_file(fallback)
                        if content:
                            rel_path = fallback.relative_to(self.repo_path)
                            all_text.append(f"Source: {rel_path}\n{content}")
                            files_processed += 1
                    elif fallback.is_dir():
                        md_files = self.get_all_md_files(fallback)
                        for md_file in md_files:
                            if files_processed >= pages_per_source:
                                break
                            content = self.read_markdown_file(md_file)
                            if content:
                                rel_path = md_file.relative_to(self.repo_path)
                                all_text.append(f"Source: {rel_path}\n{content}")
                                files_processed += 1

        print(f"Processed {files_processed} markdown files.")
        return "\n\n---PAGE BREAK---\n\n".join(all_text)

if __name__ == "__main__":
    # Test the reader locally
    scraper = GitLabScraper(repo_path="./handbook")
    result = scraper.sync(pages_per_source=10)
    print(f"Total characters extracted: {len(result)}")
    with open("gitlab_markdown_test_extract.txt", "w", encoding="utf-8") as f:
        f.write(result)
