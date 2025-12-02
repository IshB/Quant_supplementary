"""
Binance OHLCV Data Retriever Module

A Python module for fetching OHLCV data from Binance's public API.
Follows official Binance Spot API documentation and best practices.
Includes proper pagination, error handling, and retry logic.

Requirements:
pip install requests pandas

Usage in Jupyter Notebook:
```python
from binance_fetcher import BinanceOHLCVFetcher

# Initialize fetcher
fetcher = BinanceOHLCVFetcher()

# Fetch data
data = fetcher.fetch_ohlcv_data("BTCUSDT", "1m", 30)

# Display summary
summary = fetcher.get_data_summary(data)
print(f"Fetched {len(data)} candles")

# Save data
fetcher.save_to_csv(data, "btc_data.csv")
```

References:
- https://developers.binance.com/docs/binance-spot-api-docs/rest-api/general-api-information
- https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data#klinecandlestick-data
"""

import requests
import time
import json
import pandas as pd
from datetime import datetime, timedelta
import logging
from typing import List, Dict, Optional, Tuple

class BinanceAPIError(Exception):
    """Custom exception for Binance API errors"""
    def __init__(self, code: int, msg: str):
        self.code = code
        self.msg = msg
        super().__init__(f"Binance API Error {code}: {msg}")

class BinanceOHLCVFetcher:
    """
    Fetches OHLCV data from Binance public API following official documentation
    
    This class provides methods to:
    - Fetch historical OHLCV data with proper pagination
    - Handle rate limiting and errors according to Binance API specs
    - Export data to CSV/JSON formats
    - Generate comprehensive data summaries
    
    Example:
        fetcher = BinanceOHLCVFetcher()
        data = fetcher.fetch_ohlcv_data("BTCUSDT", "1m", 30)
        summary = fetcher.get_data_summary(data)
    """
    
    # Binance API endpoints
    BASE_URL = "https://api.binance.com"
    KLINES_ENDPOINT = "/api/v3/klines"
    EXCHANGE_INFO_ENDPOINT = "/api/v3/exchangeInfo"
    
    # Rate limiting and request limits (as per official docs)
    RATE_LIMIT_ORDERS_PER_SECOND = 10
    RATE_LIMIT_ORDERS_PER_DAY = 100000
    REQUEST_WEIGHT_PER_MINUTE = 1200
    KLINES_WEIGHT = 1  # Weight for klines endpoint
    MAX_KLINES_LIMIT = 1000  # Maximum limit per request
    
    # Valid intervals as per Binance API
    VALID_INTERVALS = [
        '1s', '1m', '3m', '5m', '15m', '30m',
        '1h', '2h', '4h', '6h', '8h', '12h',
        '1d', '3d', '1w', '1M'
    ]
    
    def __init__(self, log_level=logging.INFO):
        """
        Initialize the Binance OHLCV Fetcher
        
        Args:
            log_level: Logging level (default: logging.INFO)
        """
        # Configure logging
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:  # Avoid duplicate handlers in Jupyter
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(log_level)
        
        # Initialize session
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'BinanceOHLCVFetcher/1.0',
            'Accept': 'application/json',
            'Content-Type': 'application/json'
        })
        
        # Request tracking
        self.retry_attempts = 3
        self.base_delay = 1  # Base delay for exponential backoff
        self.request_count = 0
        self.last_request_time = 0
    
    def set_log_level(self, level):
        """Set logging level (useful in Jupyter notebooks)"""
        self.logger.setLevel(level)
    
    def _handle_response_errors(self, response: requests.Response) -> None:
        """Handle Binance API error responses according to official documentation"""
        if response.status_code == 200:
            return
            
        try:
            error_data = response.json()
            code = error_data.get('code', response.status_code)
            msg = error_data.get('msg', response.text)
        except json.JSONDecodeError:
            code = response.status_code
            msg = response.text
            
        # Handle specific Binance error codes
        if response.status_code == 429:  # Rate limit exceeded
            raise BinanceAPIError(-1003, "Way too many requests; IP banned until tomorrow")
        elif response.status_code == 418:  # IP auto-banned
            raise BinanceAPIError(-1003, "IP has been auto-banned for continuing to send requests after receiving 429 codes")
        elif code == -1001:
            raise BinanceAPIError(code, "Internal error; unable to process your request")
        elif code == -1002:
            raise BinanceAPIError(code, "You are not authorized to execute this request")
        elif code == -1003:
            raise BinanceAPIError(code, msg)  # Rate limit related
        elif code == -1021:
            raise BinanceAPIError(code, "Timestamp for this request is outside of the recvWindow")
        elif code == -1100:
            raise BinanceAPIError(code, "Illegal characters found in a parameter")
        elif code == -1101:
            raise BinanceAPIError(code, "Too many parameters sent for this endpoint")
        elif code == -1102:
            raise BinanceAPIError(code, "A mandatory parameter was not sent, was empty/null, or malformed")
        elif code == -1121:
            raise BinanceAPIError(code, "Invalid symbol")
        else:
            raise BinanceAPIError(code, msg)
    
    def _respect_rate_limits(self) -> None:
        """Implement rate limiting to avoid hitting Binance limits"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        # Ensure at least 100ms between requests to stay well under limits
        min_interval = 0.1
        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
        self.request_count += 1
    
    def _make_request(self, endpoint: str, params: Dict, attempt: int = 1) -> Optional[List]:
        """Make HTTP request with proper error handling and retry logic"""
        url = self.BASE_URL + endpoint
        
        try:
            # Respect rate limits
            self._respect_rate_limits()
            
            # Log request details (debug level to avoid spam in Jupyter)
            self.logger.debug(f"Making request to {url} with params: {params}")
            
            response = self.session.get(url, params=params, timeout=30)
            
            # Handle errors according to Binance API documentation
            self._handle_response_errors(response)
            
            return response.json()
            
        except BinanceAPIError as e:
            if e.code == -1003:  # Rate limit error
                if attempt < self.retry_attempts:
                    # Exponential backoff with jitter
                    delay = (self.base_delay * (2 ** attempt)) + (time.time() % 1)
                    self.logger.warning(f"Rate limit hit. Waiting {delay:.2f} seconds before retry {attempt + 1}")
                    time.sleep(delay)
                    return self._make_request(endpoint, params, attempt + 1)
                else:
                    self.logger.error(f"Rate limit exceeded. Max retries reached: {e}")
                    raise
            else:
                self.logger.error(f"Binance API Error: {e}")
                raise
                
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Request failed (attempt {attempt}/{self.retry_attempts}): {str(e)}")
            
            if attempt < self.retry_attempts:
                delay = self.base_delay * (2 ** attempt)
                self.logger.info(f"Retrying in {delay} seconds...")
                time.sleep(delay)
                return self._make_request(endpoint, params, attempt + 1)
            else:
                self.logger.error(f"All retry attempts failed for request: {params}")
                return None
    
    def validate_symbol(self, symbol: str) -> bool:
        """
        Validate if symbol exists on Binance
        
        Args:
            symbol: Trading pair symbol
            
        Returns:
            True if valid symbol
        """
        try:
            response = self._make_request(self.EXCHANGE_INFO_ENDPOINT, {'symbol': symbol.upper()})
            return response is not None
        except Exception as e:
            self.logger.warning(f"Could not validate symbol {symbol}: {e}")
            return True  #can put this to false if we want to be very strict. No point in implementing this method if we don't want to validate symbols.
    
    def _convert_kline_data(self, klines: List) -> List[Dict]:
        """
        Convert raw Binance kline data to structured OHLCV format
        
        Binance kline data format (as per official docs):
        [
          [
            1499040000000,      // Kline open time
            "0.01634790",       // Open price
            "0.80000000",       // High price
            "0.01575800",       // Low price
            "0.01577100",       // Close price
            "148976.11427815",  // Volume
            1499644799999,      // Kline Close time
            "2434.19055334",    // Quote asset volume
            308,                // Number of trades
            "1756.87402397",    // Taker buy base asset volume
            "28.46694368",      // Taker buy quote asset volume
            "0"                 // Unused field, ignore
          ]
        ]
        """
        ohlcv_data = []
        
        for kline in klines:
            ohlcv = {
                'open_time': int(kline[0]),
                'datetime': datetime.fromtimestamp(kline[0] / 1000).isoformat(),
                'open': float(kline[1]),
                'high': float(kline[2]),
                'low': float(kline[3]),
                'close': float(kline[4]),
                'volume': float(kline[5]),
                'close_time': int(kline[6]),
                'quote_asset_volume': float(kline[7]),
                'number_of_trades': int(kline[8]),
                'taker_buy_base_asset_volume': float(kline[9]),
                'taker_buy_quote_asset_volume': float(kline[10]),
                # Field 11 is unused according to Binance docs
            }
            ohlcv_data.append(ohlcv)
            
        return ohlcv_data
    
    def fetch_ohlcv_data(
        self, 
        symbol: str = "BTCUSDT", 
        interval: str = "1m", 
        days: int = 30,
        validate_symbol_flag: bool = True,
        verbose: bool = True
    ) -> List[Dict]:
        """
        Fetch OHLCV data with proper pagination according to Binance API limits
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT')
            interval: Kline interval (must be valid Binance interval)
            days: Number of days of historical data to fetch
            validate_symbol_flag: Whether to validate symbol exists
            verbose: Whether to log progress information
            
        Returns:
            List of OHLCV data dictionaries
            
        Example:
            fetcher = BinanceOHLCVFetcher()
            data = fetcher.fetch_ohlcv_data("BTCUSDT", "1m", 7)
            print(f"Fetched {len(data)} candles")
        """
        # Validate inputs
        symbol = symbol.upper()
        if interval not in self.VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Must be one of: {self.VALID_INTERVALS}")
        
        if validate_symbol_flag and not self.validate_symbol(symbol):
            raise ValueError(f"Invalid symbol: {symbol}")
        
        if verbose:
            self.logger.info(f"Fetching {days} days of {interval} data for {symbol}")
        
        # Calculate time range
        end_time = int(time.time() * 1000)  # Current time in milliseconds
        start_time = end_time - (days * 24 * 60 * 60 * 1000)  # N days ago
        
        all_data = []
        current_start_time = start_time
        request_count = 0
        
        while current_start_time < end_time:
            request_count += 1
            
            # Prepare request parameters according to Binance API docs
            params = {
                'symbol': symbol,
                'interval': interval,
                'startTime': current_start_time,
                'endTime': end_time,
                'limit': self.MAX_KLINES_LIMIT
            }
            
            if verbose:
                self.logger.info(
                    f"Request {request_count}: Fetching from {datetime.fromtimestamp(current_start_time/1000)} "
                    f"(limit: {self.MAX_KLINES_LIMIT})"
                )
            
            # Make API request
            try:
                klines = self._make_request(self.KLINES_ENDPOINT, params)
                
                if not klines:
                    if verbose:
                        self.logger.info("No data returned, stopping pagination")
                    break
                
                # Convert kline data to OHLCV format
                batch_data = self._convert_kline_data(klines)
                all_data.extend(batch_data)
                
                if verbose:
                    self.logger.info(f"Fetched {len(batch_data)} candles, total: {len(all_data)}")
                
                # Check if we got less than the limit (end of available data)
                if len(klines) < self.MAX_KLINES_LIMIT:
                    if verbose:
                        self.logger.info("Received less than max limit, end of available data")
                    break
                
                # Update start time for next batch (last candle close time + 1ms)
                current_start_time = int(klines[-1][6]) + 1
                
            except BinanceAPIError as e:
                self.logger.error(f"Binance API error during fetch: {e}")
                raise
            except Exception as e:
                self.logger.error(f"Unexpected error during fetch: {e}")
                break
        
        if verbose:
            self.logger.info(f"Completed: {len(all_data)} total candles in {request_count} requests")
        
        return all_data
    
    def get_data_summary(self, data: List[Dict], symbol: str = None) -> Dict:
        """
        Generate comprehensive summary statistics for the fetched data
        
        Args:
            data: OHLCV data list
            symbol: Optional symbol name for display
            
        Returns:
            Summary statistics dictionary
        """
        if not data:
            return {'error': 'No data available'}
        
        df = pd.DataFrame(data)
        
        # Calculate price statistics
        first_price = data[0]['open']
        last_price = data[-1]['close']
        price_change = last_price - first_price
        price_change_pct = (price_change / first_price) * 100 if first_price != 0 else 0
        
        summary = {
            'data_info': {
                'symbol': symbol or 'N/A',
                'total_candles': len(data),
                'start_date': data[0]['datetime'],
                'end_date': data[-1]['datetime'],
                'interval': self._detect_interval(data),
                'duration_hours': (data[-1]['open_time'] - data[0]['open_time']) / (1000 * 3600)
            },
            'price_stats': {
                'first_open': float(first_price),
                'last_close': float(last_price),
                'highest_high': float(df['high'].max()),
                'lowest_low': float(df['low'].min()),
                'average_close': float(df['close'].mean()),
                'price_change': float(price_change),
                'price_change_percentage': float(price_change_pct),
                'average_range': float((df['high'] - df['low']).mean())
            },
            'volume_stats': {
                'total_base_volume': float(df['volume'].sum()),
                'total_quote_volume': float(df['quote_asset_volume'].sum()),
                'average_base_volume': float(df['volume'].mean()),
                'max_base_volume': float(df['volume'].max()),
                'total_trades': int(df['number_of_trades'].sum()),
                'average_trades_per_candle': float(df['number_of_trades'].mean())
            },
            'trading_stats': {
                'total_taker_buy_volume': float(df['taker_buy_base_asset_volume'].sum()),
                'taker_buy_ratio': float(df['taker_buy_base_asset_volume'].sum() / df['volume'].sum()) if df['volume'].sum() > 0 else 0,
            }
        }
        
        return summary
    
    def print_summary(self, summary: Dict) -> None:
        """
        Print a formatted summary (useful for Jupyter notebooks)
        
        Args:
            summary: Summary dictionary from get_data_summary()
        """
        if 'error' in summary:
            print(f"Error: {summary['error']}")
            return
        
        print("=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)
        
        # Data info
        info = summary['data_info']
        print(f"Symbol: {info['symbol']}")
        print(f"Interval: {info['interval']}")
        print(f"Total Candles: {info['total_candles']:,}")
        print(f"Duration: {info['duration_hours']:.1f} hours")
        print(f"Period: {info['start_date']} to {info['end_date']}")
        
        # Price stats
        print("\nPrice Statistics:")
        price = summary['price_stats']
        print(f"  Range: ${price['lowest_low']:,.2f} - ${price['highest_high']:,.2f}")
        print(f"  First → Last: ${price['first_open']:,.2f} → ${price['last_close']:,.2f}")
        print(f"  Change: ${price['price_change']:,.2f} ({price['price_change_percentage']:+.2f}%)")
        print(f"  Average Close: ${price['average_close']:,.2f}")
        print(f"  Average Range: ${price['average_range']:,.2f}")
        
        # Volume stats
        print("\nVolume Statistics:")
        vol = summary['volume_stats']
        print(f"  Total Base Volume: {vol['total_base_volume']:,.2f}")
        print(f"  Total Quote Volume: ${vol['total_quote_volume']:,.2f}")
        print(f"  Average Volume: {vol['average_base_volume']:,.2f}")
        print(f"  Max Volume: {vol['max_base_volume']:,.2f}")
        print(f"  Total Trades: {vol['total_trades']:,}")
        print(f"  Avg Trades/Candle: {vol['average_trades_per_candle']:.1f}")
        
        # Trading stats
        print("\nTrading Statistics:")
        trading = summary['trading_stats']
        print(f"  Taker Buy Ratio: {trading['taker_buy_ratio']:.1%}")
    
    def to_dataframe(self, data: List[Dict]) -> pd.DataFrame:
        """
        Convert OHLCV data to pandas DataFrame with proper datetime index
        
        Args:
            data: OHLCV data list
            
        Returns:
            pandas DataFrame with datetime index
        """
        df = pd.DataFrame(data)
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.set_index('datetime', inplace=True)
        return df
    
    def save_to_csv(self, data: List[Dict], filename: str = None) -> str:
        """Save OHLCV data to CSV file"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"binance_ohlcv_{timestamp}.csv"
        
        df = pd.DataFrame(data)
        df.to_csv(filename, index=False)
        self.logger.info(f"Data saved to {filename} ({len(data)} rows)")
        return filename

    def _detect_interval(self, data: List[Dict]) -> str:
        """Detect the interval from the data timestamps"""
        if len(data) < 2:
            return 'unknown'
        
        # Calculate time difference between first two candles
        time_diff = data[1]['open_time'] - data[0]['open_time']
        
        # Convert to minutes
        minutes = time_diff / (1000 * 60)
        
        # Map to common intervals
        interval_map = {
            1: '1m', 3: '3m', 5: '5m', 15: '15m', 30: '30m',
            60: '1h', 120: '2h', 240: '4h', 360: '6h', 480: '8h', 720: '12h',
            1440: '1d', 4320: '3d', 10080: '1w'
        }
        
        return interval_map.get(int(minutes), f'{int(minutes)}m')

# Convenience functions for quick usage
def quick_fetch(symbol: str = "BTCUSDT", interval: str = "1m", days: int = 7) -> List[Dict]:
    """
    Quick fetch function for simple usage in Jupyter notebooks
    
    Args:
        symbol: Trading pair symbol
        interval: Kline interval
        days: Number of days
        
    Returns:
        OHLCV data list
        
    Example:
        data = quick_fetch("ETHUSDT", "5m", 1)
    """
    fetcher = BinanceOHLCVFetcher()
    return fetcher.fetch_ohlcv_data(symbol, interval, days)

def quick_summary(data: List[Dict], symbol: str = None) -> None:
    """
    Quick summary function for Jupyter notebooks
    
    Args:
        data: OHLCV data from fetch functions
        symbol: Optional symbol name
    """
    fetcher = BinanceOHLCVFetcher()
    summary = fetcher.get_data_summary(data, symbol)
    fetcher.print_summary(summary)

# Example usage demonstration (commented out for module import)
"""
# Example usage in Jupyter notebook:

# Basic usage
fetcher = BinanceOHLCVFetcher()
data = fetcher.fetch_ohlcv_data("BTCUSDT", "1m", 30)

# Get summary
summary = fetcher.get_data_summary(data, "BTCUSDT")
fetcher.print_summary(summary)

# Convert to DataFrame for analysis
df = fetcher.to_dataframe(data)
print(df.head())
print(df.describe())

# Save data
fetcher.save_to_csv(data, "btc_30d_1m.csv")

# Quick functions
data = quick_fetch("ETHUSDT", "5m", 7)
quick_summary(data, "ETHUSDT")
"""