// Controls added to the existing author panel, leaving its FFT and plot intact.
using System;
using System.Drawing;
using System.Windows.Forms;

namespace SDRSharp.Average
{
    public partial class ControlPanel
    {
        private CheckBox checkUnlimitedAverage;
        private Button buttonStopUnlimited;
        private Label unlimitedProgress;
        private CheckBox checkRemoveDC;
        private System.Windows.Forms.Timer unlimitedTimer;

        private void BuildUnlimitedControls()
        {
            int extensionHeight=Math.Max(145,Font.Height*8);
            Height+=extensionHeight;
            foreach(Control child in Controls)child.Top+=extensionHeight;
            var box=new Panel {Name="unlimitedControls",Location=new Point(4,4),
                Size=new Size(Width-8,extensionHeight-8),Anchor=AnchorStyles.Top|AnchorStyles.Left|AnchorStyles.Right};
            checkUnlimitedAverage=new CheckBox {Name="checkUnlimitedAverage",Text="无限累计 / Unlimited",Dock=DockStyle.Top,
                Height=Font.Height+12,Checked=Flags.UnlimitedAverage};
            buttonStopUnlimited=new Button {Name="buttonStopUnlimited",Text="停止累计",Dock=DockStyle.Top,Height=30};
            checkRemoveDC=new CheckBox {Name="checkRemoveDC",Text="去直流 / DC removal",Dock=DockStyle.Top,
                Height=Font.Height+12,Checked=Flags.RemoveDC};
            unlimitedProgress=new Label {Name="unlimitedProgress",Dock=DockStyle.Fill,
                Font=new Font(Font.FontFamily,8),Text="全部 FFT · 功率平均 · 手动停止"};
            box.Controls.Add(unlimitedProgress);box.Controls.Add(checkRemoveDC);box.Controls.Add(buttonStopUnlimited);box.Controls.Add(checkUnlimitedAverage);
            Controls.Add(box);
            checkUnlimitedAverage.CheckedChanged+=(_,_)=>{
                _processor?.SetUnlimitedMode(checkUnlimitedAverage.Checked);
                UpdateHistoryLimit();
                UpdateUnlimitedControls();
            };
            buttonStopUnlimited.Click+=(_,_)=>{_processor?.StopUnlimitedIntegration();UpdateUnlimitedControls();};
            checkRemoveDC.CheckedChanged+=(_,_)=>_processor?.SetDcRemoval(checkRemoveDC.Checked);
            toolTip1.SetToolTip(checkRemoveDC,"Subtract each complete FFT's complex mean. The center (LO) bin is excluded; off-center tones are retained. Changing this resets spectrum and background. This does not remove RF leakage away from DC.");
            toolTip1.SetToolTip(checkUnlimitedAverage,"Every complete FFT contributes to a fixed-memory linear-power mean until manual stop. Switching modes resets the spectrum and background.");
            toolTip1.SetToolTip(button_background,"Background stays finite: saved Intermediate x Dynamic FFT frames, then a new target integration starts.");
            unlimitedTimer=new System.Windows.Forms.Timer {Interval=300};
            unlimitedTimer.Tick+=(_,_)=>UpdateUnlimitedControls();unlimitedTimer.Start();
            Disposed+=(_,_)=>{unlimitedTimer.Stop();unlimitedTimer.Dispose();};
            UpdateUnlimitedControls();
        }

        private void UpdateUnlimitedControls()
        {
            bool active=Flags.UnlimitedAverage;
            comboBox2.Enabled=trackBarAverage.Enabled=textBoxAverage.Enabled=!active;
            checkBox1.Enabled=!active;
            if(active && checkBox1.Checked)checkBox1.Checked=false;
            button3.Enabled=!active && !Flags.multiple_save;
            bool stopped=_processor?.UnlimitedStopped==true;
            buttonStopUnlimited.Enabled=active && !stopped;
            button_stop.Enabled=!active || !stopped;
            if(active)
            {
                textBoxAverage.Text="∞";
                long frames=0;double seconds=0;
                if(_processor!=null && !_processor.TryReadUnlimitedProgress(out frames,out seconds))return;
                unlimitedProgress.Text=$"{frames:N0} FFT · {seconds:F2} s\n"
                    +(stopped?"已停止；Reset ave.重新开始":Flags.start_stop?"功率累计中；手动停止":"已暂停；可继续");
            }
            else
            {
                string count=((long)Flags.Average*Flags.Intermediate_average).ToString();
                if(textBoxAverage.Text!=count)textBoxAverage.Text=count;
                unlimitedProgress.Text="原滑动平均 / Sliding average";
            }
        }

        private void UpdateHistoryLimit()
        {
            int limit=Flags.UnlimitedAverage?10000:IFProcessor.MaximumHistoryFrames(Flags.Max_BufferSize);
            // SetProcessor/SetBuffers already normalized Flags under the worker lock.
            trackBarAverage.Maximum=limit;
            trackBarAverage.Value=Math.Clamp(Flags.Average,trackBarAverage.Minimum,limit);
            toolTip1.SetToolTip(trackBarAverage,$"At this FFT size, sliding history permits 1..{limit} groups (128 MiB maximum). Unlimited uses fixed memory.");
        }
    }
}
