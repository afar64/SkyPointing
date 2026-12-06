using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;

namespace SDRSharp.Average
{
    public sealed class ScanControlServer : IDisposable
    {
        private readonly TcpListener _listener;
        private readonly Func<string,string> _dispatch;
        private Thread _thread;
        private volatile bool _running;
        private TcpClient _current;
        public int Port => ((IPEndPoint)_listener.LocalEndpoint).Port;
        public ScanControlServer(int port, Func<string,string> dispatch)
        {
            _listener=new TcpListener(IPAddress.Loopback,port);_dispatch=dispatch;
        }
        public void Start()
        {
            _listener.Start(4);_running=true;
            _thread=new Thread(Run){IsBackground=true,Name="IF Average scan API"};_thread.Start();
        }
        private void Run()
        {
            while(_running)
            {
                try
                {
                    using var client=_listener.AcceptTcpClient();_current=client;
                    client.ReceiveTimeout=1500;client.SendTimeout=1500;
                    using var stream=client.GetStream();
                    var bytes=new byte[4097];int length=0;
                    while(length<bytes.Length)
                    {
                        int b=stream.ReadByte();if(b<0 || b==10)break;
                        bytes[length++]=(byte)b;
                    }
                    string reply=length>4096 ? JsonSerializer.Serialize(new {ok=false,error_code="request_too_large"})
                        : _dispatch(Encoding.UTF8.GetString(bytes,0,length));
                    byte[] output=Encoding.UTF8.GetBytes(reply+"\n");stream.Write(output,0,output.Length);
                }
                catch(Exception e) when(e is IOException || e is SocketException || e is ObjectDisposedException) { }
                finally { _current=null; }
            }
        }
        public void Dispose()
        {
            _running=false;_listener.Stop();_current?.Close();
            if(_thread!=null && _thread!=Thread.CurrentThread)_thread.Join(2500);
        }
    }
}
