import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from textblob import TextBlob
import pickle

class StockSentimentAnalyzer:
    """Analyze sentiment from financial news and social media for stocks."""
    
    def __init__(self):
        """Initialize sentiment analyzer with VADER sentiment lexicon."""
        self.sentiment_scores = {}
        self.text_features = []
        
    def analyze_text_sentiment(self, text: str) -> Dict[str, float]:
        """Analyze sentiment of a given text using TextBlob.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with polarity, subjectivity, and sentiment label
        """
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity  # -1 to 1
        subjectivity = blob.sentiment.subjectivity  # 0 to 1
        
        if polarity > 0.1:
            sentiment = 'positive'
        elif polarity < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
            
        return {
            'text': text,
            'polarity': polarity,
            'subjectivity': subjectivity,
            'sentiment': sentiment
        }
    
    def analyze_batch(self, texts: List[str]) -> pd.DataFrame:
        """Analyze sentiment for multiple texts.
        
        Args:
            texts: List of texts to analyze
            
        Returns:
            DataFrame with sentiment analysis results
        """
        results = []
        for text in texts:
            result = self.analyze_text_sentiment(text)
            results.append(result)
        
        return pd.DataFrame(results)
    
    def aggregate_sentiment(self, sentiment_df: pd.DataFrame) -> Dict[str, any]:
        """Aggregate sentiment scores across multiple texts.
        
        Args:
            sentiment_df: DataFrame with sentiment scores
            
        Returns:
            Dictionary with aggregated sentiment metrics
        """
        avg_polarity = sentiment_df['polarity'].mean()
        avg_subjectivity = sentiment_df['subjectivity'].mean()
        
        positive_count = (sentiment_df['sentiment'] == 'positive').sum()
        negative_count = (sentiment_df['sentiment'] == 'negative').sum()
        neutral_count = (sentiment_df['sentiment'] == 'neutral').sum()
        total = len(sentiment_df)
        
        sentiment_ratio = (positive_count - negative_count) / total if total > 0 else 0
        
        return {
            'avg_polarity': avg_polarity,
            'avg_subjectivity': avg_subjectivity,
            'positive_count': positive_count,
            'negative_count': negative_count,
            'neutral_count': neutral_count,
            'sentiment_ratio': sentiment_ratio,
            'total_texts': total
        }
    
    def predict_sentiment_signal(self, sentiment_df: pd.DataFrame) -> str:
        """Generate trading signal based on aggregated sentiment.
        
        Args:
            sentiment_df: DataFrame with sentiment scores
            
        Returns:
            Trading signal: 'buy', 'sell', or 'hold'
        """
        agg = self.aggregate_sentiment(sentiment_df)
        ratio = agg['sentiment_ratio']
        
        if ratio > 0.3:
            return 'buy'
        elif ratio < -0.3:
            return 'sell'
        else:
            return 'hold'
    
    def extract_features(self, text: str) -> Dict[str, float]:
        """Extract linguistic features from text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with text features
        """
        blob = TextBlob(text)
        words = text.lower().split()
        
        return {
            'word_count': len(words),
            'sentence_count': len(blob.sentences),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity
        }


if __name__ == '__main__':
    # Example usage
    analyzer = StockSentimentAnalyzer()
    
    # Sample financial news texts
    news_texts = [
        "Apple stock surged today on strong quarterly earnings",
        "Microsoft faces regulatory challenges affecting growth",
        "Tech sector shows mixed signals with moderate volume",
        "Google announces record profits and expansion plans",
        "Market concerns over rising interest rates impact valuations"
    ]
    
    # Analyze sentiments
    sentiment_df = analyzer.analyze_batch(news_texts)
    print("Sentiment Analysis Results:")
    print(sentiment_df)
    
    # Aggregate sentiment
    agg_sentiment = analyzer.aggregate_sentiment(sentiment_df)
    print("\nAggregated Sentiment:")
    for key, value in agg_sentiment.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    
    # Get trading signal
    signal = analyzer.predict_sentiment_signal(sentiment_df)
    print(f"\nTrading Signal: {signal}")
